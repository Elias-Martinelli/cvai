from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from kcalcv import own
from kcalcv.llm import Estimate, EstimateCache


def _setup(tmp_path: Path) -> Path:
    table = own.init_own(tmp_path)
    Image.fromarray(np.full((30, 40, 3), 120, dtype=np.uint8)).save(tmp_path / "photos" / "a.jpg")
    table.write_text("image,name,mass_g,kcal,notes\na.jpg,Pasta,300,450,\n")
    return tmp_path


def test_init_own_does_not_overwrite(tmp_path: Path) -> None:
    table = own.init_own(tmp_path)
    table.write_text("image,name,mass_g,kcal,notes\nx.jpg,x,1,2,\n")
    own.init_own(tmp_path)
    assert "x.jpg" in table.read_text()


def test_load_own_reports_missing_photo(tmp_path: Path) -> None:
    table = own.init_own(tmp_path)
    table.write_text("image,name,mass_g,kcal,notes\nmissing.jpg,x,1,2,\n")
    with pytest.raises(FileNotFoundError):
        own.load_own(tmp_path)


def test_score_own_runs_llm_estimators(tmp_path: Path) -> None:
    root = _setup(tmp_path)

    def fake(image_b64: str, prompt: str) -> Estimate:
        return Estimate(dish="pasta", mass_g=280, kcal=400)

    df = own.score_own(root, None, None, {"fake": ("m", fake)}, EstimateCache(tmp_path / "c.jsonl"))
    assert df.loc[0, "kcal_fake"] == 400
    summary = own.summarise(df)
    assert summary.loc[0, "estimator"] == "fake"
    assert summary.loc[0, "mae"] == pytest.approx(50)


def test_summarise_ignores_missing_estimates() -> None:
    df = pd.DataFrame({"kcal": [100.0, 200.0], "kcal_x": [110.0, np.nan]})
    assert own.summarise(df).loc[0, "n"] == 1
