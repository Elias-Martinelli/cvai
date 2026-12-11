import numpy as np
import pytest

from kcalcv import depth

TABLE_RAW = 4000  # 400 mm in 0.1 mm units
PLATE_RAW = 3500  # plate surface 50 mm above the table


def _scene(food_height_mm: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic overhead scene: table, white square plate, red square of food."""
    raw = np.full((120, 160), TABLE_RAW, dtype=np.float32)
    rgb = np.full((120, 160, 3), 60, dtype=np.uint8)  # dark table
    raw[20:100, 30:130] = PLATE_RAW
    rgb[20:100, 30:130] = 240  # white plate
    raw[45:75, 65:95] = PLATE_RAW - food_height_mm * depth.UNITS_PER_MM
    rgb[45:75, 65:95] = (200, 30, 30)  # red food
    return raw, rgb


def test_to_mm_detects_units_and_marks_invalid() -> None:
    raw = np.array([[0, 4000], [3500, 3600]], dtype=np.float32)
    mm = depth.to_mm(raw)
    assert np.isnan(mm[0, 0])
    assert mm[0, 1] == pytest.approx(400.0)
    old = depth.to_mm(np.array([[400, 350]], dtype=np.float32))  # stored in mm already
    assert old[0, 0] == pytest.approx(400.0)


def test_fill_invalid_uses_nearest_value() -> None:
    mm = np.array([[1.0, np.nan, 3.0]], dtype=np.float32)
    filled = depth.fill_invalid(mm)
    assert np.isfinite(filled).all()
    assert filled[0, 1] in (1.0, 3.0)


def test_white_mask_separates_plate_from_food() -> None:
    _, rgb = _scene()
    white = depth.white_mask(rgb)
    assert white[30, 40]
    assert not white[60, 80]
    assert not white[5, 5]


def test_analyse_finds_food_and_volume() -> None:
    raw, rgb = _scene(food_height_mm=20.0)
    result = depth.analyse(raw, rgb)
    assert result.food_mask[60, 80]
    assert not result.food_mask[30, 40]
    expected_ml = 30 * 30 * 2.0 * depth.PIXEL_AREA_CM2  # 900 px, 2 cm high
    assert result.volume_ml == pytest.approx(expected_ml, rel=0.1)


def test_analyse_empty_table_has_no_food() -> None:
    raw = np.full((60, 80), TABLE_RAW, dtype=np.float32)
    rgb = np.full((60, 80, 3), 60, dtype=np.uint8)
    result = depth.analyse(raw, rgb)
    assert not result.food_mask.any()
    assert result.volume_ml == 0.0


def test_analyse_rejects_mismatched_shapes() -> None:
    raw, rgb = _scene()
    with pytest.raises(ValueError):
        depth.analyse(raw[:10], rgb)
