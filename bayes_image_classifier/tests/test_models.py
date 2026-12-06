import unittest

import numpy as np

from src.fruit_classifier.metrics import classification_report
from src.fruit_classifier.models import GaussianNaiveBayes, KNNClassifier, StandardScaler


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([
            [0.90, 0.10], [0.85, 0.15], [0.95, 0.05],
            [0.10, 0.90], [0.15, 0.85], [0.05, 0.95],
        ], dtype=float)
        self.y = np.array(["apple", "apple", "apple", "banana", "banana", "banana"])

    def test_gaussian_naive_bayes(self):
        model = GaussianNaiveBayes().fit(self.X, self.y)
        predictions = model.predict(np.array([[0.92, 0.08], [0.08, 0.92]]))
        self.assertEqual(predictions.tolist(), ["apple", "banana"])
        probabilities = model.predict_proba(np.array([[0.92, 0.08]]))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=7)

    def test_knn(self):
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(self.X)
        model = KNNClassifier(k=3).fit(X_scaled, self.y)
        query = scaler.transform(np.array([[0.91, 0.09], [0.09, 0.91]]))
        self.assertEqual(model.predict(query).tolist(), ["apple", "banana"])

    def test_metrics(self):
        summary, per_class, matrix = classification_report(
            np.array(["apple", "apple", "banana", "banana"]),
            np.array(["apple", "banana", "banana", "banana"]),
            ["apple", "banana"],
        )
        self.assertAlmostEqual(summary["accuracy"], 0.75)
        self.assertAlmostEqual(summary["precision_macro"], (1.0 + 2 / 3) / 2)
        self.assertAlmostEqual(summary["recall_macro"], (0.5 + 1.0) / 2)
        self.assertEqual(matrix.tolist(), [[1, 1], [0, 2]])
        self.assertIn("apple", per_class)


if __name__ == "__main__":
    unittest.main()
