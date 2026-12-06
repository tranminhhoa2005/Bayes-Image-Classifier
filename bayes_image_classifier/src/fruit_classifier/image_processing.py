from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_SIZE = (128, 128)
HISTOGRAM_BINS = 8
COLOR_FEATURE_LENGTH = HISTOGRAM_BINS * 3
# A compact, dependency-free HOG layout: 4x4 cells, each with 9 edge directions.
# This deliberately avoids relying on optional OpenCV contrib/build features.
HOG_CELLS_PER_AXIS = 4
HOG_BINS = 9
IMAGE_FEATURE_LENGTH = HOG_CELLS_PER_AXIS * HOG_CELLS_PER_AXIS * HOG_BINS


def decode_image(image_source: str | Path | bytes | bytearray) -> np.ndarray:
    """Read an image from a path or encoded bytes and return an RGB array."""
    if isinstance(image_source, (str, Path)):
        image = cv2.imread(str(image_source), cv2.IMREAD_COLOR)
    else:
        encoded = np.frombuffer(image_source, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Không đọc được ảnh: {image_source}")

    image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def extract_color_features(image_source: str | Path | bytes | bytearray) -> np.ndarray:
    """Extract a 24-dimensional normalized HSV histogram (8 bins/channel)."""
    rgb_image = decode_image(image_source)
    hsv_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)

    features: list[float] = []
    channel_ranges = ((0, 180), (0, 256), (0, 256))

    for channel_index, value_range in enumerate(channel_ranges):
        histogram = cv2.calcHist(
            [hsv_image], [channel_index], None, [HISTOGRAM_BINS],
            [value_range[0], value_range[1]],
        ).flatten()
        total = float(histogram.sum())
        if total > 0:
            histogram = histogram / total
        features.extend(histogram.astype(np.float64).tolist())

    return np.asarray(features, dtype=np.float64)


def extract_hog_features(image_source: str | Path | bytes | bytearray) -> np.ndarray:
    """Extract normalized HOG features describing edges and object shape."""
    rgb_image = decode_image(image_source)
    gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    gradient_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gradient_x, gradient_y, angleInDegrees=True)
    # Edges pointing in opposite directions describe the same contour orientation.
    angle = angle % 180.0
    cell_size = IMAGE_SIZE[0] // HOG_CELLS_PER_AXIS
    parts: list[np.ndarray] = []
    for row in range(HOG_CELLS_PER_AXIS):
        for column in range(HOG_CELLS_PER_AXIS):
            row_slice = slice(row * cell_size, (row + 1) * cell_size)
            col_slice = slice(column * cell_size, (column + 1) * cell_size)
            histogram, _ = np.histogram(
                angle[row_slice, col_slice], bins=HOG_BINS, range=(0, 180),
                weights=magnitude[row_slice, col_slice],
            )
            parts.append(histogram)
    features = np.concatenate(parts).astype(np.float64)
    norm = float(np.linalg.norm(features))
    return features / norm if norm > 0 else features


def extract_features(
    image_source: str | Path | bytes | bytearray,
    use_color: bool = True,
    use_image: bool = False,
) -> np.ndarray:
    """Return the selected feature vector in a stable color/image order."""
    if not use_color and not use_image:
        raise ValueError("Hãy chọn ít nhất một yếu tố: màu sắc hoặc hình ảnh.")

    features: list[np.ndarray] = []
    if use_color:
        features.append(extract_color_features(image_source))
    if use_image:
        features.append(extract_hog_features(image_source))
    return np.concatenate(features).astype(np.float64)


def feature_description(use_color: bool, use_image: bool) -> list[tuple[str, str, int]]:
    """Human-readable descriptions used by the Vietnamese UI."""
    descriptions: list[tuple[str, str, int]] = []
    if use_color:
        descriptions.append(("Màu sắc HSV", "Histogram 8 mức cho Hue, Saturation và Value", COLOR_FEATURE_LENGTH))
    if use_image:
        descriptions.append(("Hình dạng/cấu trúc", "HOG từ ảnh xám: các cạnh, hướng và cấu trúc vật thể", IMAGE_FEATURE_LENGTH))
    return descriptions
