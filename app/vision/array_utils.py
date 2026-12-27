"""Small image-array guards for parser and OCR boundaries."""

from __future__ import annotations

import numpy as np


def normalize_image_array(image: np.ndarray, *, allow_empty: bool = False) -> np.ndarray:
    """Return a contiguous uint8 image array suitable for native libraries."""

    array = np.asarray(image)
    if array.size == 0:
        if allow_empty:
            return np.ascontiguousarray(array.astype(np.uint8, copy=False))
        raise ValueError("image crop must be non-empty")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)
