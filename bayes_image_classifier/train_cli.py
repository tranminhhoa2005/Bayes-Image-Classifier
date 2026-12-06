from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.fruit_classifier.pipeline import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện và đánh giá Bayes so với k-NN")
    parser.add_argument("--data", default=str(Path(__file__).resolve().parent / "dataset"), help="Thư mục dữ liệu")
    parser.add_argument("--k", type=int, default=5, help="Số láng giềng của k-NN")
    parser.add_argument("--test-size", type=float, default=0.2, help="Tỷ lệ kiểm thử, ví dụ 0.2")
    parser.add_argument("--seed", type=int, default=42, help="Random state")
    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k phải lớn hơn hoặc bằng 1")

    result = train_and_evaluate(args.data, k=args.k, test_size=args.test_size, random_state=args.seed)
    print(f"Số ảnh: {len(result.dataset.labels)}")
    print(f"Số lớp: {', '.join(result.labels)}")
    print(f"Train: {len(result.train_indices)} | Test: {len(result.test_indices)}")

    for evaluation in (result.bayes, result.knn):
        print(f"\n{evaluation.name}")
        print(f"Accuracy        : {evaluation.summary['accuracy']:.4f}")
        print(f"Precision macro : {evaluation.summary['precision_macro']:.4f}")
        print(f"Recall macro    : {evaluation.summary['recall_macro']:.4f}")
        print("Confusion matrix (rows=actual, columns=predicted):")
        print(np.array2string(evaluation.confusion))


if __name__ == "__main__":
    main()
