from __future__ import annotations

import numpy as np


class GaussianNaiveBayes:
    """Gaussian Naive Bayes implemented directly with NumPy."""

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        if var_smoothing <= 0:
            raise ValueError("var_smoothing phải lớn hơn 0")
        self.var_smoothing = float(var_smoothing)
        self.classes_: np.ndarray | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.variances_: np.ndarray | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "GaussianNaiveBayes":
        X = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels)
        if X.ndim != 2 or len(X) != len(y) or len(X) == 0:
            raise ValueError("Dữ liệu huấn luyện không hợp lệ")
        if not np.isfinite(X).all():
            raise ValueError("Đặc trưng chứa NaN hoặc giá trị vô hạn")

        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_log_prior_ = np.log(counts / counts.sum())
        self.means_ = np.vstack([X[y == class_name].mean(axis=0) for class_name in self.classes_])

        raw_variances = np.vstack([
            X[y == class_name].var(axis=0) for class_name in self.classes_
        ])
        epsilon = self.var_smoothing * max(float(X.var(axis=0).max()), 1.0)
        self.variances_ = raw_variances + epsilon
        return self

    def _joint_log_likelihood(self, features: np.ndarray) -> np.ndarray:
        if any(value is None for value in (self.classes_, self.class_log_prior_, self.means_, self.variances_)):
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")

        X = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if X.shape[1] != self.means_.shape[1]:
            raise ValueError("Số chiều đặc trưng không khớp với dữ liệu huấn luyện")

        difference = X[:, None, :] - self.means_[None, :, :]
        log_probability = -0.5 * (
            np.log(2.0 * np.pi * self.variances_[None, :, :])
            + (difference ** 2) / self.variances_[None, :, :]
        )
        return log_probability.sum(axis=2) + self.class_log_prior_[None, :]

    def predict(self, features: np.ndarray) -> np.ndarray:
        scores = self._joint_log_likelihood(features)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        scores = self._joint_log_likelihood(features)
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        return probabilities / probabilities.sum(axis=1, keepdims=True)


class KNNClassifier:
    """k-Nearest Neighbors implemented directly with NumPy."""

    def __init__(self, k: int = 5) -> None:
        if k < 1:
            raise ValueError("k phải là số nguyên lớn hơn hoặc bằng 1")
        self.k = int(k)
        self.features_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "KNNClassifier":
        X = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels)
        if X.ndim != 2 or len(X) != len(y) or len(X) == 0:
            raise ValueError("Dữ liệu huấn luyện không hợp lệ")
        if not np.isfinite(X).all():
            raise ValueError("Đặc trưng chứa NaN hoặc giá trị vô hạn")
        self.features_ = X.copy()
        self.labels_ = y.copy()
        self.k = min(self.k, len(self.features_))
        return self

    def kneighbors(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.features_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")

        X = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if X.shape[1] != self.features_.shape[1]:
            raise ValueError("Số chiều đặc trưng không khớp với dữ liệu huấn luyện")

        # Euclidean distance: sqrt(sum((x - x_train)^2))
        distances = np.sqrt(((X[:, None, :] - self.features_[None, :, :]) ** 2).sum(axis=2))
        neighbor_indices = np.argsort(distances, axis=1)[:, :self.k]
        neighbor_distances = np.take_along_axis(distances, neighbor_indices, axis=1)
        return neighbor_distances, neighbor_indices

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.labels_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")

        _, neighbor_indices = self.kneighbors(features)
        predictions: list[str] = []
        for row_indices in neighbor_indices:
            neighbor_labels = self.labels_[row_indices]
            values, counts = np.unique(neighbor_labels, return_counts=True)
            # np.unique sorts labels, so ties are resolved deterministically.
            predictions.append(str(values[np.argmax(counts)]))
        return np.asarray(predictions, dtype=str)

    def neighbor_votes(self, features: np.ndarray) -> list[dict[str, object]]:
        """Return nearest labels/distances and vote ratios for explanation in the UI."""
        if self.labels_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")
        distances, indices = self.kneighbors(features)
        details: list[dict[str, object]] = []
        for row_distances, row_indices in zip(distances, indices):
            labels = self.labels_[row_indices]
            values, counts = np.unique(labels, return_counts=True)
            votes = {str(value): int(count) for value, count in zip(values, counts)}
            details.append({
                "neighbors": [
                    {"label": str(label), "distance": float(distance)}
                    for label, distance in zip(labels, row_distances)
                ],
                "votes": votes,
                "vote_ratios": {label: count / len(labels) for label, count in votes.items()},
            })
        return details


class StandardScaler:
    """Small train-only standardizer used to scale features for k-NN."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, features: np.ndarray) -> "StandardScaler":
        X = np.asarray(features, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler chưa được huấn luyện")
        return (np.asarray(features, dtype=np.float64) - self.mean_) / self.scale_

    def fit_transform(self, features: np.ndarray) -> np.ndarray:
        return self.fit(features).transform(features)
