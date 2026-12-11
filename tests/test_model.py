from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from kcalcv import benchmark, features, metrics
from kcalcv.model import CalorieNet, ModelConfig, to_input, to_scalars


def test_errors_matches_paper_definition() -> None:
    err = metrics.errors(np.array([100.0, 300.0]), np.array([150.0, 250.0]))
    assert err.mae == pytest.approx(50.0)
    assert err.mae_pct_of_mean == pytest.approx(25.0)  # 50 / mean(200)


def test_errors_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        metrics.errors(np.zeros(2), np.zeros(3))


def test_resize_rgb_handles_portrait_photos() -> None:
    portrait = np.zeros((400, 300, 3), dtype=np.uint8)
    out = features.resize_rgb(portrait)
    assert out.shape == (features.IMG_H, features.IMG_W, 3)


@pytest.mark.parametrize("variant", ["rgb", "rgbd_vol"])
def test_calorie_net_forward_shapes(variant: str) -> None:
    cfg = ModelConfig(variant, kcal_scale=200.0, mass_scale=200.0, volume_scale=500.0)
    rgb = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    height = np.zeros((2, 64, 64), dtype=np.float16)
    x = to_input(rgb, height, cfg)
    assert x.shape == (2, 4 if cfg.use_depth else 3, 64, 64)
    s = to_scalars(np.array([100.0, 0.0]), np.array([0.2, 0.0]), cfg)
    net = CalorieNet(cfg, pretrained=False).eval()
    with torch.no_grad():
        assert net(x, s).shape == (2, 2)


def test_depth_variant_requires_height() -> None:
    cfg = ModelConfig("rgbd", 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        to_input(np.zeros((1, 8, 8, 3), dtype=np.uint8), None, cfg)


def test_report_includes_models_llms_and_paper(tmp_path: Path) -> None:
    models, runs = tmp_path / "models", tmp_path / "runs"
    models.mkdir()
    runs.mkdir()
    frame = {"dish_id": ["a", "b"], "kcal_true": [100.0, 200.0], "kcal_pred": [110.0, 190.0]}
    pd.DataFrame(frame).to_csv(models / "rgb_test.csv", index=False)
    pd.DataFrame(frame).iloc[:1].to_csv(runs / "llm_claude.csv", index=False)
    text = benchmark.report(models, runs)
    assert "| rgb | 2 | 10.0" in text
    assert "llm_claude" in text
    assert "2D direct prediction" in text
