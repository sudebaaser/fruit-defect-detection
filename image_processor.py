from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_DIM = 1000
MIN_BACKGROUND_DISTANCE = 40

FRUIT_PRESETS = {
    "apple": {"v_drop": 75, "h_delta": 18},
    "tomato": {"v_drop": 75, "h_delta": 15},
    "pear": {"v_drop": 44, "h_delta": 7},
    "banana": {"v_drop": 75, "h_delta": 14},
}


@dataclass
class AnalysisResult:
    original_rgb: np.ndarray
    fruit_mask: np.ndarray
    defect_mask: np.ndarray
    annotated_rgb: np.ndarray
    fruit_pixels: int
    defect_pixels: int
    defect_percentage: float
    defect_count: int


def decode_uploaded_image(file_bytes: bytes) -> np.ndarray:
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ValueError("File size exceeds 10 MB limit.")

    buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Could not decode image file.")
    return image_bgr


def resize_if_needed(image_bgr: np.ndarray, max_dim: int = MAX_IMAGE_DIM) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    largest = max(height, width)
    if largest <= max_dim:
        return image_bgr

    scale = max_dim / float(largest)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_AREA)


def compute_dominant_hue(hue_values: np.ndarray) -> float:
    angles = hue_values.astype(np.float64) * (2.0 * np.pi / 180.0)
    mean_angle = np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))
    if mean_angle < 0:
        mean_angle += 2.0 * np.pi
    return float(mean_angle * (180.0 / (2.0 * np.pi)))


def segment_fruit_surface(
    image_bgr: np.ndarray,
    morph_kernel_size: int = 5,
) -> np.ndarray:
    blurred = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)

    height, width = image_bgr.shape[:2]
    border = max(2, int(0.05 * min(height, width)))
    border_pixels = np.concatenate(
        [
            lab[:border].reshape(-1, 3),
            lab[-border:].reshape(-1, 3),
            lab[:, :border].reshape(-1, 3),
            lab[:, -border:].reshape(-1, 3),
        ]
    )
    background_color = np.median(border_pixels, axis=0)

    distance = np.linalg.norm(lab - background_color, axis=2)
    distance_8bit = np.clip(distance * 2.0, 0, 255).astype(np.uint8)
    otsu_threshold, _ = cv2.threshold(
        distance_8bit, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold = max(otsu_threshold, MIN_BACKGROUND_DISTANCE)
    raw_mask = np.where(distance_8bit > threshold, 255, 0).astype(np.uint8)

    open_size = min(
        21, max(morph_kernel_size * 2 + 1, int(min(height, width) * 0.08) | 1)
    )
    close_size = max(11, morph_kernel_size * 2 + 1)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
    closed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, close_kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)

    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    fg_pixels = opened > 0
    if np.any(fg_pixels):
        dominant_hue = compute_dominant_hue(hsv[:, :, 0][fg_pixels])
        if not (30.0 <= dominant_hue <= 88.0):
            green_leaf = cv2.inRange(hsv, np.array([30, 40, 20]), np.array([88, 255, 255]))
            opened = cv2.bitwise_and(opened, cv2.bitwise_not(green_leaf))
            small_kernel = np.ones((morph_kernel_size, morph_kernel_size), dtype=np.uint8)
            opened = cv2.morphologyEx(opened, cv2.MORPH_OPEN, small_kernel)

    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fruit_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    if not contours:
        return fruit_mask

    largest_contour = max(contours, key=cv2.contourArea)
    total_pixels = image_bgr.shape[0] * image_bgr.shape[1]
    if cv2.contourArea(largest_contour) < 0.01 * total_pixels:
        return fruit_mask

    cv2.drawContours(fruit_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
    return fruit_mask


def detect_surface_defects(
    image_bgr: np.ndarray,
    fruit_mask: np.ndarray,
    v_drop: int = 75,
    h_delta: int = 18,
    min_defect_area: int = 100,
    morph_kernel_size: int = 5,
) -> tuple[np.ndarray, list[np.ndarray]]:
    clean_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    if cv2.countNonZero(fruit_mask) == 0:
        return clean_mask, []

    edge_kernel = np.ones((7, 7), dtype=np.uint8)
    search_mask = cv2.erode(fruit_mask, edge_kernel)
    if cv2.countNonZero(search_mask) == 0:
        search_mask = fruit_mask

    blurred = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.float32)
    saturation = hsv[:, :, 1].astype(np.int16)
    value = hsv[:, :, 2].astype(np.int16)

    full_inside = fruit_mask > 0
    inside = search_mask > 0
    ref_value = int(np.percentile(value[full_inside], 90))
    bright_ref = (
        full_inside
        & (value >= np.percentile(value[full_inside], 85))
        & (saturation >= 40)
    )
    ref_mask = bright_ref if np.any(bright_ref) else full_inside
    dominant_hue = compute_dominant_hue(hue[ref_mask])
    ref_sat = int(np.percentile(saturation[inside], 75))

    hue_diff = np.abs(hue - dominant_hue)
    hue_diff = np.minimum(hue_diff, 180.0 - hue_diff)

    very_dark = (value < min(ref_value - v_drop, 105)) & (
        (saturation < 165) | (hue_diff > 10) | (value < 45)
    )
    dull_bruise = (value < min(ref_value - 10, 195)) & (
        saturation < min(135, max(25, ref_sat - 65))
    )
    off_hue = (
        (value < ref_value - max(18, v_drop // 2))
        & (hue_diff > h_delta)
        & (saturation >= 40)
    )
    candidate = np.where(
        (very_dark | dull_bruise | off_hue) & inside, 255, 0
    ).astype(np.uint8)

    kernel = np.ones((morph_kernel_size, morph_kernel_size), dtype=np.uint8)
    opened = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    closed = cv2.bitwise_and(closed, fruit_mask)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_defect_area]
    if valid_contours:
        cv2.drawContours(clean_mask, valid_contours, -1, 255, thickness=cv2.FILLED)

    return clean_mask, valid_contours


def analyze_fruit_image(
    image_bgr: np.ndarray,
    v_drop: int = 60,
    h_delta: int = 12,
    min_defect_area: int = 100,
    morph_kernel_size: int = 5,
) -> AnalysisResult:
    resized_bgr = resize_if_needed(image_bgr)
    fruit_mask = segment_fruit_surface(
        resized_bgr,
        morph_kernel_size=morph_kernel_size,
    )
    defect_mask, defect_contours = detect_surface_defects(
        resized_bgr,
        fruit_mask,
        v_drop=v_drop,
        h_delta=h_delta,
        min_defect_area=min_defect_area,
        morph_kernel_size=morph_kernel_size,
    )

    fruit_pixels = int(cv2.countNonZero(fruit_mask))
    defect_pixels = int(cv2.countNonZero(defect_mask))
    defect_percentage = (defect_pixels / fruit_pixels) * 100.0 if fruit_pixels > 0 else 0.0

    annotated_bgr = resized_bgr.copy()
    fruit_contours, _ = cv2.findContours(fruit_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if fruit_contours:
        cv2.drawContours(annotated_bgr, fruit_contours, -1, (0, 200, 0), 2)

    for index, contour in enumerate(defect_contours, start=1):
        cv2.drawContours(annotated_bgr, [contour], -1, (0, 0, 255), 2)
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(annotated_bgr, (x, y), (x + w, y + h), (0, 140, 255), 2)
        cv2.putText(
            annotated_bgr,
            f"#{index}",
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return AnalysisResult(
        original_rgb=cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB),
        fruit_mask=fruit_mask,
        defect_mask=defect_mask,
        annotated_rgb=cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
        fruit_pixels=fruit_pixels,
        defect_pixels=defect_pixels,
        defect_percentage=defect_percentage,
        defect_count=len(defect_contours),
    )
