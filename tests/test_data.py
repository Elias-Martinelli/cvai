from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kcalcv import data

ROW = [
    "dish_1",
    "300.5",
    "200",
    "10",
    "30",
    "20",
    "ingr_1",
    "rice",
    "150",
    "195",
    "0.5",
    "42",
    "4",
    "ingr_2",
    "egg",
    "50",
    "105.5",
    "9.5",
    "-12",
    "16",
]


def test_parse_metadata_row_reads_dish_and_ingredients() -> None:
    dish = data.parse_metadata_row(ROW)
    assert dish.dish_id == "dish_1"
    assert dish.kcal == pytest.approx(300.5)
    assert dish.mass_g == 200
    assert dish.ingredients == ("rice", "egg")


def test_parse_metadata_row_rejects_truncated_ingredient() -> None:
    with pytest.raises(ValueError):
        data.parse_metadata_row(ROW[:-1])


def _make_root(tmp_path: Path) -> Path:
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "dish_metadata_cafe1.csv").write_text(",".join(ROW) + "\n")
    splits = tmp_path / "dish_ids" / "splits"
    splits.mkdir(parents=True)
    (splits / "depth_train_ids.txt").write_text("dish_1\ndish_missing\n")
    (splits / "depth_test_ids.txt").write_text("")
    img_dir = data.overhead_dir(tmp_path, "dish_1")
    img_dir.mkdir(parents=True)
    Image.fromarray(np.full((4, 6), 3500, dtype=np.uint16)).save(img_dir / "depth_raw.png")
    Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(img_dir / "rgb.png")
    return tmp_path


def test_load_metadata_indexes_by_dish(tmp_path: Path) -> None:
    df = data.load_metadata(_make_root(tmp_path))
    assert df.loc["dish_1", "ingredients"] == "rice; egg"


def test_load_split_skips_dishes_without_images(tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    assert data.load_split(root, "train") == ["dish_1"]
    assert data.load_split(root, "test") == []


def test_load_split_skips_empty_depth_file(tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    (data.overhead_dir(root, "dish_1") / "depth_raw.png").write_bytes(b"")
    assert data.load_split(root, "train") == []


def test_load_split_rejects_unknown_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        data.load_split(tmp_path, "val")


def test_load_depth_keeps_16_bit_values(tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    depth = data.load_depth(data.overhead_dir(root, "dish_1") / "depth_raw.png")
    assert depth.dtype == np.float32
    assert depth.max() == 3500
