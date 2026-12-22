import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from image_processor import (
    FRUIT_PRESETS,
    analyze_fruit_image,
    decode_uploaded_image,
    resize_if_needed,
)

FRUIT_COLORS_BGR = {
    "apple": (30, 30, 200),
    "tomato": (40, 50, 220),
    "pear": (60, 200, 170),
    "banana": (0, 200, 230),
}
DARK_SPOT_BGR = (20, 40, 60)


def build_test_fruit(fruit="apple", background_value=240, spot_radius=30, spot_color=DARK_SPOT_BGR):
    image = np.full((500, 500, 3), background_value, dtype=np.uint8)
    cv2.circle(image, (250, 250), 150, FRUIT_COLORS_BGR[fruit], thickness=-1)
    if spot_radius > 0:
        cv2.circle(image, (250, 250), spot_radius, spot_color, thickness=-1)
    return image


def run_analysis(image, fruit="apple", **overrides):
    settings = dict(FRUIT_PRESETS[fruit])
    settings.update(overrides)
    return analyze_fruit_image(image, **settings)


def test_decode_rejects_empty_bytes():
    with pytest.raises(ValueError):
        decode_uploaded_image(b"")


def test_decode_rejects_invalid_bytes():
    with pytest.raises(ValueError):
        decode_uploaded_image(b"this is not an image")


def test_decode_valid_png():
    ok, encoded = cv2.imencode(".png", build_test_fruit())
    assert ok
    assert decode_uploaded_image(encoded.tobytes()).shape == (500, 500, 3)


def test_resize_keeps_aspect_ratio():
    big = np.zeros((2000, 1000, 3), dtype=np.uint8)
    assert resize_if_needed(big, max_dim=1000).shape[:2] == (1000, 500)


@pytest.mark.parametrize("fruit", list(FRUIT_COLORS_BGR))
def test_defect_percentage_matches_known_spot(fruit):
    result = run_analysis(build_test_fruit(fruit, spot_radius=30), fruit)
    expected = (30 ** 2) / (150 ** 2) * 100.0
    assert result.defect_count == 1
    assert abs(result.defect_percentage - expected) < 1.0


@pytest.mark.parametrize("fruit", list(FRUIT_COLORS_BGR))
def test_healthy_fruit_has_no_defects(fruit):
    result = run_analysis(build_test_fruit(fruit, spot_radius=0), fruit)
    assert result.fruit_pixels > 0
    assert result.defect_count == 0
    assert result.defect_percentage < 0.5


def test_hue_difference_is_detected():
    image = build_test_fruit("banana", spot_radius=30, spot_color=(20, 90, 145))
    result = run_analysis(image, "banana", v_drop=120, h_delta=8)
    assert result.defect_count == 1


def test_percentage_uses_fruit_pixels_only():
    result = run_analysis(build_test_fruit(spot_radius=30))
    total_pixels = result.original_rgb.shape[0] * result.original_rgb.shape[1]
    assert result.fruit_pixels < total_pixels
    assert result.defect_percentage == pytest.approx(
        result.defect_pixels / result.fruit_pixels * 100.0
    )


def test_percentage_is_same_on_light_and_dark_background():
    light = run_analysis(build_test_fruit(background_value=240, spot_radius=30))
    dark = run_analysis(build_test_fruit(background_value=20, spot_radius=30))
    assert abs(light.defect_percentage - dark.defect_percentage) < 1.0
    assert abs(light.fruit_pixels - dark.fruit_pixels) < 0.02 * light.fruit_pixels


def test_no_fruit_returns_zero_without_error():
    blank = np.full((300, 300, 3), 240, dtype=np.uint8)
    result = run_analysis(blank)
    assert result.fruit_pixels == 0
    assert result.defect_pixels == 0
    assert result.defect_percentage == 0.0


def test_defect_mask_is_inside_fruit_mask():
    result = run_analysis(build_test_fruit(spot_radius=30))
    outside = cv2.bitwise_and(result.defect_mask, cv2.bitwise_not(result.fruit_mask))
    assert cv2.countNonZero(outside) == 0


def test_green_leaf_excluded_on_red_fruit():
    image = build_test_fruit("apple", spot_radius=0)
    cv2.ellipse(image, (365, 130), (55, 25), -20, 0, 360, (40, 175, 55), thickness=-1)
    result = run_analysis(image, "apple")
    assert result.defect_count == 0
    assert result.defect_percentage < 0.5


def test_oversized_file_rejected():
    oversized = b"\x00" * (10 * 1024 * 1024 + 1)
    with pytest.raises(ValueError):
        decode_uploaded_image(oversized)
