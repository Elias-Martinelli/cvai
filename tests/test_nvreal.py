from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from kcalcv import nvreal
from kcalcv.llm import Estimate, EstimateCache


def _dataset(root: Path) -> Path:
    (root / nvreal.METADATA_FILE).write_text(
        "dish_id,total_food_weight,total_calories,food_item_type_1,food_item_type_2\n"
        "1,100,200,red-apple,\n2,300,900,steak,carrot\n3,50,60,carrot,\n"
    )
    images = root / "images"
    images.mkdir()
    img = Image.fromarray(np.full((30, 40, 3), 120, dtype=np.uint8))
    for name in ("dish_1_IMG_1_jpeg.rf.a.jpg", "dish_1_IMG_2_jpeg.rf.b.jpg", "dish_2_IMG_3.jpg"):
        img.save(images / name)
    (images / "dish_1_IMG_1_jpeg.rf.a.jpg:Zone.Identifier").write_text("x")
    (images / "other.jpg").write_bytes(b"")
    return root


def test_load_photos_joins_weighed_values(tmp_path: Path) -> None:
    photos = nvreal.load_photos(_dataset(tmp_path))
    assert photos["dish_id"].tolist() == [1, 1, 2]
    assert photos["kcal"].tolist() == [200, 200, 900]
    assert photos["items"].iloc[-1] == "steak; carrot"


def test_load_dishes_reports_missing_metadata(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        nvreal.load_dishes(tmp_path)


def test_load_photos_reports_empty_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        nvreal.load_photos(tmp_path)


def test_score_cnn_averages_views(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    photos = nvreal.load_photos(_dataset(tmp_path))
    preds = iter([(100.0, 1.0), (300.0, 1.0), (500.0, 1.0)])
    monkeypatch.setattr(nvreal, "predict_photo", lambda *_: next(preds))
    table = nvreal.score_cnn(photos, None, None)
    assert table.loc[1, "kcal_cnn"] == 200
    assert table.loc[1, "kcal_cnn_one_photo"] == 100
    assert table.loc[2, "photos"] == 1


def test_sample_dishes_is_nested() -> None:
    ids = pd.Index(range(20))
    assert nvreal.sample_dishes(ids, 5).tolist() == nvreal.sample_dishes(ids, 10)[:5].tolist()


def test_add_llms_respects_limit(tmp_path: Path) -> None:
    photos = nvreal.load_photos(_dataset(tmp_path))
    table = photos.groupby("dish_id")[["kcal"]].first()

    def fake(image_b64: str, prompt: str) -> Estimate:
        return Estimate(dish="x", mass_g=1, kcal=400)

    cache = EstimateCache(tmp_path / "c.jsonl")
    out = nvreal.add_llms(table, photos, {"fake": ("m", fake)}, cache, limit=1)
    assert out["kcal_fake"].notna().sum() == 1


def test_summarise_splits_by_training_range() -> None:
    table = pd.DataFrame({"kcal": [100.0, 200.0, 2000.0], "kcal_cnn": [110.0, 190.0, 500.0]})
    res = nvreal.summarise(table, np.array([100.0, 500.0])).set_index(["subset", "estimator"])
    assert res.loc[("all", "cnn"), "n"] == 3
    assert res.loc[("in_train_range", "cnn"), "mae"] == pytest.approx(10)
    assert res.loc[("all", "cnn"), "spearman"] == pytest.approx(1)


def test_summarise_compares_on_dishes_the_llm_saw() -> None:
    table = pd.DataFrame(
        {"kcal": [100.0, 200.0], "kcal_cnn": [100.0, 0.0], "kcal_llm": [150.0, np.nan]}
    )
    res = nvreal.summarise(table, np.array([500.0])).set_index(["subset", "estimator"])
    assert res.loc[("shared_with_llm", "cnn"), "n"] == 1
