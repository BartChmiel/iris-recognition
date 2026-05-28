from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    r: float

    def as_int_tuple(self) -> tuple[int, int, int]:
        return int(round(self.x)), int(round(self.y)), int(round(self.r))


@dataclass(frozen=True)
class SegmentationResult:
    pupil: Circle
    iris: Circle
    ok: bool
    message: str = ""


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def preprocess_for_segmentation(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.medianBlur(enhanced, 5)


def segment_iris(gray: np.ndarray) -> SegmentationResult:
    if gray.ndim != 2:
        raise ValueError("Segmentation expects a grayscale image.")

    h, w = gray.shape
    blurred = preprocess_for_segmentation(gray)
    pupil = _detect_pupil(gray, blurred)
    if pupil is None:
        return _fallback_segmentation(
            gray, "Pupil was not detected, fallback estimation was used."
        )

    iris = _detect_iris(gray, blurred, pupil)
    if iris is None:
        iris = _estimate_iris_from_pupil(gray, pupil)
        return SegmentationResult(
            pupil=pupil,
            iris=iris,
            ok=False,
            message="Iris was not detected, fallback estimation was used.",
        )

    if not _geometry_is_valid((h, w), pupil, iris):
        iris = _estimate_iris_from_pupil(gray, pupil)
        return SegmentationResult(
            pupil=pupil,
            iris=iris,
            ok=False,
            message="Detected geometry was unrealistic.",
        )

    return SegmentationResult(pupil=pupil, iris=iris, ok=True)


def _detect_pupil(gray: np.ndarray, blurred: np.ndarray) -> Circle | None:
    h, w = gray.shape
    min_dim = min(h, w)
    candidates: list[tuple[float, Circle]] = []

    threshold_values = {
        max(18, int(np.percentile(blurred, percentile)))
        for percentile in (5, 8, 12, 16)
    }
    otsu_value, _ = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    threshold_values.add(max(18, int(otsu_value * 0.75)))

    for threshold_value in threshold_values:
        _, dark_mask = cv2.threshold(
            blurred, threshold_value, 255, cv2.THRESH_BINARY_INV
        )
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, close_kernel)
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, open_kernel)

        contours, _ = cv2.findContours(
            dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            if (
                area < math.pi * (min_dim * 0.035) ** 2
                or area > math.pi * (min_dim * 0.24) ** 2
            ):
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            circularity = 4.0 * math.pi * area / (perimeter * perimeter)
            if circularity < 0.38:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] <= 0:
                continue
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
            (_, _), enclosing_radius = cv2.minEnclosingCircle(contour)
            area_radius = math.sqrt(area / math.pi)
            radius = max(area_radius * 1.12, enclosing_radius * 0.96)
            if radius < min_dim * 0.035 or radius > min_dim * 0.24:
                continue
            circle = Circle(cx, cy, radius)
            mean_inside = _circle_mean(gray, circle)
            center_penalty = _relative_distance_to_center((h, w), cx, cy)
            radius_prior = -abs((radius / min_dim) - 0.15) * 90.0
            score = (
                (255.0 - mean_inside)
                + 90.0 * circularity
                + 35.0 * (radius / min_dim)
                + radius_prior
            )
            score -= 45.0 * center_penalty
            candidates.append((score, circle))

    hough = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min_dim // 8),
        param1=80,
        param2=18,
        minRadius=max(8, int(min_dim * 0.025)),
        maxRadius=max(12, int(min_dim * 0.18)),
    )
    if hough is not None:
        for x, y, r in np.round(hough[0]).astype(float):
            circle = Circle(x, y, r)
            mean_inside = _circle_mean(gray, circle)
            center_penalty = _relative_distance_to_center((h, w), x, y)
            radius_prior = -abs((r / min_dim) - 0.15) * 70.0
            score = (255.0 - mean_inside) - 45.0 * center_penalty + radius_prior
            candidates.append((score, circle))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _detect_iris(gray: np.ndarray, blurred: np.ndarray, pupil: Circle) -> Circle | None:
    h, w = gray.shape
    min_dim = min(h, w)
    radial_candidate = _detect_iris_radial(gray, pupil)
    if radial_candidate is not None and _geometry_is_valid(
        (h, w), pupil, radial_candidate
    ):
        return radial_candidate

    edges = cv2.Canny(blurred, 40, 110)

    mask = np.full_like(edges, 255)
    cv2.circle(mask, (int(pupil.x), int(pupil.y)), int(pupil.r * 1.45), 0, -1)
    edges = cv2.bitwise_and(edges, edges, mask=mask)

    min_radius = max(int(pupil.r * 1.75), int(min_dim * 0.16))
    max_radius = min(int(pupil.r * 3.35), int(min_dim * 0.43))
    if min_radius >= max_radius:
        max_radius = min_dim // 2

    hough = cv2.HoughCircles(
        edges,
        cv2.HOUGH_GRADIENT,
        dp=1.3,
        minDist=max(30, int(pupil.r * 2.0)),
        param1=120,
        param2=22,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if hough is None:
        return None

    candidates: list[tuple[float, Circle]] = []
    for x, y, r in np.round(hough[0]).astype(float):
        circle = Circle(x, y, r)
        if not _geometry_is_valid((h, w), pupil, circle):
            continue
        center_distance = math.hypot(x - pupil.x, y - pupil.y)
        edge_score = _circle_edge_support(edges, circle)
        radius_prior = -abs((r / max(pupil.r, 1.0)) - 2.35) * 22.0
        score = edge_score - center_distance * 0.45 + radius_prior
        candidates.append((score, circle))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _detect_iris_radial(gray: np.ndarray, pupil: Circle) -> Circle | None:
    h, w = gray.shape
    min_dim = min(h, w)
    min_radius = max(int(pupil.r * 1.45), int(min_dim * 0.18))
    max_radius = min(int(pupil.r * 2.8), int(min_dim * 0.43))
    if min_radius >= max_radius:
        return None

    angles = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    horizontal = np.abs(np.sin(angles)) < 0.45
    angles = angles[horizontal]
    cos_theta = np.cos(angles)
    sin_theta = np.sin(angles)

    radii = np.arange(min_radius, max_radius + 1)
    profile = []
    for radius in radii:
        xs = np.round(pupil.x + radius * cos_theta).astype(np.int32)
        ys = np.round(pupil.y + radius * sin_theta).astype(np.int32)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if valid.sum() < len(xs) * 0.6:
            profile.append(np.nan)
        else:
            profile.append(float(np.median(gray[ys[valid], xs[valid]])))

    values = np.array(profile, dtype=np.float32)
    if np.isnan(values).all():
        return None
    finite_mean = float(np.nanmean(values))
    values = np.where(np.isnan(values), finite_mean, values)
    kernel = np.ones(7, dtype=np.float32) / 7.0
    smooth = np.convolve(values, kernel, mode="same")
    gradient = np.gradient(smooth)

    valid_slice = slice(4, max(5, len(radii) - 4))
    if len(radii[valid_slice]) == 0:
        return None
    best_offset = int(np.argmax(gradient[valid_slice])) + valid_slice.start
    best_radius = float(radii[best_offset])
    if gradient[best_offset] < 1.0:
        return None
    return Circle(pupil.x, pupil.y, best_radius)


def _fallback_segmentation(gray: np.ndarray, message: str) -> SegmentationResult:
    h, w = gray.shape
    min_dim = min(h, w)
    pupil = Circle(w / 2.0, h / 2.0, min_dim * 0.075)
    iris = _estimate_iris_from_pupil(gray, pupil)
    return SegmentationResult(pupil=pupil, iris=iris, ok=False, message=message)


def _estimate_iris_from_pupil(gray: np.ndarray, pupil: Circle) -> Circle:
    h, w = gray.shape
    min_dim = min(h, w)
    radius = min(max(pupil.r * 2.35, min_dim * 0.22), min_dim * 0.43)
    x = float(np.clip(pupil.x, radius + 2, w - radius - 2))
    y = float(np.clip(pupil.y, radius + 2, h - radius - 2))
    return Circle(x, y, radius)


def _geometry_is_valid(shape: tuple[int, int], pupil: Circle, iris: Circle) -> bool:
    h, w = shape
    if iris.r <= pupil.r * 1.55:
        return False
    if iris.r > min(h, w) * 0.46:
        return False
    if math.hypot(iris.x - pupil.x, iris.y - pupil.y) > iris.r * 0.28:
        return False
    if iris.x - iris.r < -5 or iris.x + iris.r > w + 5:
        return False
    if iris.y - iris.r < -5 or iris.y + iris.r > h + 5:
        return False
    return True


def _circle_mean(gray: np.ndarray, circle: Circle) -> float:
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.circle(mask, (int(circle.x), int(circle.y)), max(1, int(circle.r)), 255, -1)
    values = gray[mask > 0]
    if values.size == 0:
        return 255.0
    return float(values.mean())


def _circle_edge_support(
    edges: np.ndarray, circle: Circle, samples: int = 360
) -> float:
    angles = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
    xs = np.round(circle.x + circle.r * np.cos(angles)).astype(np.int32)
    ys = np.round(circle.y + circle.r * np.sin(angles)).astype(np.int32)
    valid = (xs >= 0) & (xs < edges.shape[1]) & (ys >= 0) & (ys < edges.shape[0])
    if not valid.any():
        return 0.0
    return float((edges[ys[valid], xs[valid]] > 0).mean() * 100.0)


def _relative_distance_to_center(shape: tuple[int, int], x: float, y: float) -> float:
    h, w = shape
    return math.hypot((x - w / 2.0) / w, (y - h / 2.0) / h)


def draw_segmentation(gray: np.ndarray, segmentation: SegmentationResult) -> np.ndarray:
    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.circle(
        color,
        segmentation.iris.as_int_tuple()[:2],
        segmentation.iris.as_int_tuple()[2],
        (0, 180, 0),
        2,
    )
    cv2.circle(
        color,
        segmentation.pupil.as_int_tuple()[:2],
        segmentation.pupil.as_int_tuple()[2],
        (0, 0, 255),
        2,
    )
    cv2.circle(color, segmentation.pupil.as_int_tuple()[:2], 2, (255, 0, 0), 2)
    return color
