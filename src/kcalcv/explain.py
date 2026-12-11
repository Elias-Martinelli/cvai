"""Run Grad-CAM over the test split: example grid and "does the model look at the food?"."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from kcalcv import features, gradcam
from kcalcv.model import to_input, to_scalars
from kcalcv.train import load_model

logger = logging.getLogger(__name__)

EXAMPLES_PER_GROUP = 4


def test_cams(
    variant: str, model_dir: Path, root: Path, cache_dir: Path
) -> tuple[features.SplitArrays, np.ndarray, pd.DataFrame]:
    """Grad-CAM for every test dish.

    Args:
        variant: Model variant to explain.
        model_dir: Holds ``<variant>.pt`` and ``<variant>_test.csv``.
        root: Nutrition5k root.
        cache_dir: Feature cache.

    Returns:
        Test arrays, heatmaps (N, H, W) and a per-dish table with errors and focus shares.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_dir / f"{variant}.pt", device)
    cfg = model.config
    te = features.load_or_build(root, cache_dir, "test")
    preds = pd.read_csv(model_dir / f"{variant}_test.csv").set_index("dish_id").loc[te.dish_ids]
    cams = np.zeros(te.food_height.shape, dtype=np.float32)
    on_food, area = [], []
    for i in range(len(te.dish_ids)):
        sl = slice(i, i + 1)
        heights = te.food_height[sl] if cfg.use_depth else None
        x = to_input(te.rgb[sl], heights, cfg).to(device)
        s = to_scalars(te.volume_ml[sl], te.food_area[sl], cfg).to(device)
        cams[i] = gradcam.grad_cam(model, x, s)
        stats = gradcam.focus(cams[i], te.food_height[i] > 0)
        on_food.append(stats.cam_on_food)
        area.append(stats.food_area)
    table = pd.DataFrame(
        {
            "dish_id": te.dish_ids,
            "kcal_true": te.kcal,
            "kcal_pred": preds["kcal_pred"].to_numpy(),
            "cam_on_food": on_food,
            "food_area": area,
        }
    )
    table["abs_err"] = (table["kcal_pred"] - table["kcal_true"]).abs()
    return te, cams, table


def example_grid(te: features.SplitArrays, cams: np.ndarray, table: pd.DataFrame) -> np.ndarray:
    """Best and worst predictions as photo / heatmap pairs, one dish per row.

    Args:
        te: Test arrays.
        cams: Heatmaps.
        table: Output of ``test_cams``.

    Returns:
        ``uint8`` RGB grid image.
    """
    order = table.sort_values("abs_err").index.to_numpy()
    picks = list(order[:EXAMPLES_PER_GROUP]) + list(order[-EXAMPLES_PER_GROUP:])
    rows = []
    for rank, i in enumerate(picks):
        tag = "good" if rank < EXAMPLES_PER_GROUP else "bad"
        true, pred = table.loc[i, "kcal_true"], table.loc[i, "kcal_pred"]
        photo = gradcam.label(te.rgb[i], f"{tag}: true {true:.0f} kcal")
        heat = gradcam.label(gradcam.overlay_cam(te.rgb[i], cams[i]), f"predicted {pred:.0f} kcal")
        rows.append(np.concatenate([photo, heat], axis=1))
    return np.concatenate(rows, axis=0)


def run(variant: str, model_dir: Path, root: Path, cache_dir: Path, out_dir: Path) -> dict:
    """Write ``gradcam_<variant>.png``, a per-dish CSV and a JSON summary.

    Args:
        variant: Model variant to explain.
        model_dir: Trained models.
        root: Nutrition5k root.
        cache_dir: Feature cache.
        out_dir: Output directory (``runs/``).

    Returns:
        The summary dictionary.
    """
    te, cams, table = test_cams(variant, model_dir, root, cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(example_grid(te, cams, table)).save(out_dir / f"gradcam_{variant}.png")
    table.to_csv(out_dir / f"gradcam_{variant}.csv", index=False)
    valid = table.dropna(subset=["cam_on_food"])
    has_food = valid[valid["food_area"] > 0]
    worst = has_food["abs_err"] >= table["abs_err"].quantile(0.75)
    summary = {
        "variant": variant,
        "n": int(len(table)),
        "mean_cam_on_food": float(has_food["cam_on_food"].mean()),
        "mean_food_area": float(has_food["food_area"].mean()),
        "share_dishes_cam_more_on_food_than_area": float(
            (has_food["cam_on_food"] > has_food["food_area"]).mean()
        ),
        "cam_on_food_worst_quarter": float(has_food.loc[worst, "cam_on_food"].mean()),
        "cam_on_food_rest": float(has_food.loc[~worst, "cam_on_food"].mean()),
    }
    (out_dir / f"gradcam_{variant}.json").write_text(json.dumps(summary, indent=2))
    logger.info("Grad-CAM %s: %s", variant, summary)
    return summary
