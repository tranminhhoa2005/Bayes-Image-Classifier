from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .dataset import ImageDataset, load_dataset, stratified_split
from .image_processing import extract_features, feature_description
from .metrics import classification_report
from .models import GaussianNaiveBayes, KNNClassifier, StandardScaler


@dataclass
class ModelEvaluation:
    name: str
    summary: dict[str, float]
    per_class: dict[str, dict[str, float]]
    confusion: np.ndarray
    predictions: np.ndarray
    model: object
    prediction_time_seconds: float


@dataclass
class TrainingResult:
    labels: list[str]
    dataset: ImageDataset
    train_indices: np.ndarray
    test_indices: np.ndarray
    bayes: ModelEvaluation
    knn: ModelEvaluation
    knn_scaler: StandardScaler
    use_color: bool
    use_image: bool

    @property
    def selected_features(self) -> list[tuple[str, str, int]]:
        return feature_description(self.use_color, self.use_image)

    def predict_image(self, image_source: str | Path | bytes) -> dict[str, object]:
        """Classify one image and retain evidence for an explainable comparison."""
        raw_features = extract_features(image_source, self.use_color, self.use_image).reshape(1, -1)
        bayes_model = self.bayes.model
        knn_model = self.knn.model
        if not isinstance(bayes_model, GaussianNaiveBayes) or not isinstance(knn_model, KNNClassifier):
            raise RuntimeError("Mô hình chưa sẵn sàng")
        # The scaler was fitted only on training images, preventing test/upload leakage.
        features = self.knn_scaler.transform(raw_features)
        bayes_start = perf_counter()
        bayes_prediction = str(bayes_model.predict(features)[0])
        bayes_elapsed = perf_counter() - bayes_start
        probabilities = bayes_model.predict_proba(features)[0]
        knn_start = perf_counter()
        knn_prediction = str(knn_model.predict(features)[0])
        knn_elapsed = perf_counter() - knn_start
        vote_info = knn_model.neighbor_votes(features)[0]
        return {
            "bayes": bayes_prediction,
            "knn": knn_prediction,
            "bayes_priors": {
                str(label): float(np.exp(log_prior))
                for label, log_prior in zip(bayes_model.classes_, bayes_model.class_log_prior_)
            },
            "bayes_probabilities": {str(label): float(value) for label, value in zip(bayes_model.classes_, probabilities)},
            "knn_neighbors": vote_info["neighbors"],
            "knn_votes": vote_info["votes"],
            "knn_vote_ratios": vote_info["vote_ratios"],
            "bayes_time_seconds": bayes_elapsed,
            "knn_time_seconds": knn_elapsed,
            "raw_features": raw_features.ravel(),
            "scaled_features": features.ravel(),
        }


def train_and_evaluate(
    dataset_dir: str | Path,
    k: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
    use_color: bool = True,
    use_image: bool = False,
) -> TrainingResult:
    if not use_color and not use_image:
        raise ValueError("Hãy chọn ít nhất một yếu tố phân tích.")
    dataset = load_dataset(dataset_dir, use_color=use_color, use_image=use_image)
    labels = sorted(np.unique(dataset.labels).tolist())
    train_indices, test_indices = stratified_split(dataset.labels, test_size, random_state)

    X_train = dataset.features[train_indices]
    y_train = dataset.labels[train_indices]
    X_test = dataset.features[test_indices]
    y_test = dataset.labels[test_indices]

    # One scaler is fitted only on training data and used by both algorithms.
    # Thus they receive the same selected feature vector on a fair scale.
    knn_scaler = StandardScaler()
    X_train_scaled = knn_scaler.fit_transform(X_train)
    X_test_scaled = knn_scaler.transform(X_test)

    bayes_model = GaussianNaiveBayes().fit(X_train_scaled, y_train)
    bayes_start = perf_counter()
    bayes_predictions = bayes_model.predict(X_test_scaled)
    bayes_prediction_time = perf_counter() - bayes_start
    bayes_summary, bayes_per_class, bayes_matrix = classification_report(
        y_test, bayes_predictions, labels
    )

    knn_model = KNNClassifier(k=k).fit(X_train_scaled, y_train)
    knn_start = perf_counter()
    knn_predictions = knn_model.predict(X_test_scaled)
    knn_prediction_time = perf_counter() - knn_start
    knn_summary, knn_per_class, knn_matrix = classification_report(
        y_test, knn_predictions, labels
    )

    return TrainingResult(
        labels=labels,
        dataset=dataset,
        train_indices=train_indices,
        test_indices=test_indices,
        bayes=ModelEvaluation(
            name="Gaussian Naive Bayes", summary=bayes_summary,
            per_class=bayes_per_class, confusion=bayes_matrix,
            predictions=bayes_predictions, model=bayes_model,
            prediction_time_seconds=bayes_prediction_time,
        ),
        knn=ModelEvaluation(
            name=f"k-NN (k={knn_model.k})", summary=knn_summary,
            per_class=knn_per_class, confusion=knn_matrix,
            predictions=knn_predictions, model=knn_model,
            prediction_time_seconds=knn_prediction_time,
        ),
        knn_scaler=knn_scaler,
        use_color=use_color,
        use_image=use_image,
    )
