from pathlib import Path

import pandas as pd
import pytest

from kcalcv import complexity


def test_abs_pct_error_is_relative_to_truth() -> None:
    err = complexity.abs_pct_error(pd.Series([50.0, 300.0]), pd.Series([100.0, 200.0]))
    assert err.tolist() == pytest.approx([50.0, 50.0])


def test_by_group_compares_models_per_group() -> None:
    table = pd.DataFrame(
        {
            "true": [100.0, 100.0, 200.0],
            "cnn": [110.0, 90.0, 100.0],
            "llm": [150.0, 100.0, 190.0],
            "group": pd.Categorical(["a", "a", "b"], categories=["a", "b", "empty"]),
        }
    )
    out = complexity.by_group(table, "true", "cnn", "llm").set_index("group")
    assert list(out.index) == ["a", "b"]  # empty categories are skipped
    assert out.loc["a", "n"] == 2
    assert out.loc["a", "cnn_mdape"] == pytest.approx(10.0)
    assert out.loc["a", "llm_mdape"] == pytest.approx(25.0)
    assert out.loc["b", "llm_closer_pct"] == pytest.approx(100.0)
    assert out.loc["b", "cnn_ratio"] == pytest.approx(0.5)


def test_phone_table_counts_distinct_food_types(tmp_path: Path) -> None:
    pd.DataFrame(
        {
            "dish_id": [1, 2, 3],
            "kcal": [100.0, 200.0, 300.0],
            "items": ["apple; apple", "rib; carrot; carrot", "a; b; c; d"],
            "kcal_cnn": [90.0, 150.0, 100.0],
            "kcal_deepseek": [80.0, None, 250.0],
        }
    ).to_csv(tmp_path / "nvreal_dishes.csv", index=False)
    table = complexity.phone_table(tmp_path, "deepseek")
    assert table["dish_id"].tolist() == [1, 3]  # dish 2 was not asked
    assert table["items"].tolist() == [1, 4]
    assert table["group"].astype(str).tolist() == ["1 Sorte", "4+ Sorten"]


def test_phone_table_needs_provider_column(tmp_path: Path) -> None:
    pd.DataFrame({"dish_id": [1], "kcal": [1.0], "items": ["a"]}).to_csv(
        tmp_path / "nvreal_dishes.csv", index=False
    )
    with pytest.raises(KeyError):
        complexity.phone_table(tmp_path, "deepseek")
