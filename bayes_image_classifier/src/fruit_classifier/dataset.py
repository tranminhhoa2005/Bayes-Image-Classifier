from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .image_processing import IMAGE_EXTENSIONS, extract_features


@dataclass
class ImageDataset:
    features: np.ndarray
    labels: np.ndarray
    paths: list[Path]
    skipped_files: list[str]


def load_dataset(
    dataset_dir: str | Path, use_color: bool = True, use_image: bool = False,
) -> ImageDataset:
    """Load images and extract exactly the feature factors selected by the user."""
    root = Path(dataset_dir).expanduser()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {root}")

    class_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    class_dirs = [path for path in class_dirs if not path.name.startswith(".")]
    if len(class_dirs) < 2:
        raise ValueError(
            "Cần ít nhất 2 thư mục lớp ảnh bên trong thư mục dữ liệu. "
            "Ví dụ: dataset/apple, dataset/banana, dataset/orange."
        )

    all_features: list[np.ndarray] = []
    all_labels: list[str] = []
    all_paths: list[Path] = []
    skipped: list[str] = []

    for class_dir in class_dirs:
        files = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            skipped.append(f"{class_dir}: không có ảnh hợp lệ")
            continue

        for image_path in files:
            try:
                feature = extract_features(image_path, use_color, use_image)
                all_features.append(feature)
                all_labels.append(class_dir.name)
                all_paths.append(image_path)
            except (ValueError, OSError, cv2.error) as error:
                skipped.append(f"{image_path}: {error}")

    if not all_features:
        raise ValueError("Không tìm thấy ảnh hợp lệ. Hãy kiểm tra dữ liệu đầu vào.")

    return ImageDataset(
        features=np.vstack(all_features),
        labels=np.asarray(all_labels, dtype=str),
        paths=all_paths,
        skipped_files=skipped,
    )


def stratified_split(
    labels: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices so every class is represented in train and test sets."""
    if not 0.05 <= test_size <= 0.5:
        raise ValueError("test_size phải nằm trong khoảng 0.05 đến 0.5")

    rng = np.random.default_rng(random_state)
    train_indices: list[int] = []
    test_indices: list[int] = []

    for class_name in np.unique(labels):
        class_indices = np.flatnonzero(labels == class_name)
        if len(class_indices) < 2:
            raise ValueError(
                f"Lớp '{class_name}' chỉ có {len(class_indices)} ảnh. "
                "Mỗi lớp cần ít nhất 2 ảnh để chia train/test."
            )

        shuffled = rng.permutation(class_indices)
        test_count = max(1, int(round(len(shuffled) * test_size)))
        test_count = min(test_count, len(shuffled) - 1)
        test_indices.extend(shuffled[:test_count].tolist())
        train_indices.extend(shuffled[test_count:].tolist())

    return rng.permutation(train_indices), rng.permutation(test_indices)
