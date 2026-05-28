from __future__ import annotations

import math

import cv2
import numpy as np

from .config import NormalizationConfig
from .segmentation import SegmentationResult


def normalize_iris(
    gray: np.ndarray,
    segmentation: SegmentationResult,
    config: NormalizationConfig = NormalizationConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Unwrap the iris ring into a rectangular image and return image plus valid mask."""
    h, w = gray.shape
    radial = config.radial_resolution
    angular = config.angular_resolution

    theta = np.linspace(0.0, 2.0 * math.pi, angular, endpoint=False, dtype=np.float32)
    radius = np.linspace(0.0, 1.0, radial, dtype=np.float32)[:, None]
    cos_theta = np.cos(theta)[None, :]
    sin_theta = np.sin(theta)[None, :]

    pupil = segmentation.pupil
    iris = segmentation.iris

    pupil_x = pupil.x + pupil.r * cos_theta
    pupil_y = pupil.y + pupil.r * sin_theta
    iris_x = iris.x + iris.r * cos_theta
    iris_y = iris.y + iris.r * sin_theta

    map_x = ((1.0 - radius) * pupil_x + radius * iris_x).astype(np.float32)
    map_y = ((1.0 - radius) * pupil_y + radius * iris_y).astype(np.float32)

    normalized = cv2.remap(
        gray,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    in_bounds = (map_x >= 0) & (map_x < w - 1) & (map_y >= 0) & (map_y < h - 1)
    intensity_mask = (normalized > 5) & (normalized < 245)
    eyelid_mask = _estimate_eyelid_mask(normalized)
    valid_mask = in_bounds & intensity_mask & eyelid_mask
    return normalized, valid_mask


def _estimate_eyelid_mask(normalized: np.ndarray) -> np.ndarray:
    """Mask rows that are often dominated by eyelids or eyelashes after unwrapping."""
    h, w = normalized.shape
    mask = np.ones((h, w), dtype=bool)

    top = max(2, int(h * 0.06))
    bottom = max(2, int(h * 0.04))
    mask[:top, :] = False
    mask[h - bottom :, :] = False

    dark_columns = (normalized < 12).mean(axis=0) > 0.35
    if dark_columns.any():
        expanded = (
            np.convolve(
                dark_columns.astype(np.uint8), np.ones(5, dtype=np.uint8), mode="same"
            )
            > 0
        )
        mask[:, expanded] = False
    return mask
