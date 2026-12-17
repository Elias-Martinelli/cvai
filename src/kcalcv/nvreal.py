"""External test on NutritionVerse-Real: phone photos of weighed dishes, never trained on.

Download (Kaggle login needed): nutritionverse/nutritionverse-real, unpacked to ``data/nvreal``.
Each dish has several photos from different angles, so predictions are averaged per dish and
the spread between the angles is reported as well.
"""

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kcalcv import metrics
from kcalcv.llm import EstimateCache, Estimator, estimate_photo
from kcalcv.model import CalorieNet
from kcalcv.own import predict_photo

logger = logging.getLogger(__name__)

METADATA_FILE = "nutritionverse_dish_metadata3.csv"
PHOTO_NAME = re.compile(r"dish_(\d+)_.*\.jpg")
SEED = 42
# Nutrition5k has a few absurd labels, so the maximum would not describe its kcal range.
TRAIN_RANGE_QUANTILE = 0.99


def load_dishes(root: Path) -> pd.DataFrame:
    """Read the weighed values per dish.

    Args:
        root: Usually ``data/nvreal``.

    Returns:
        Table indexed by ``dish_id`` (int) with ``kcal``, ``mass_g`` and ``items``.

    Raises:
        FileNotFoundError: If the metadata file is missing.
    """
    path = root / METADATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} missing, see the README for the download")
    raw = pd.read_csv(path).set_index("dish_id")
    names = raw[[c for c in raw.columns if c.startswith("food_item_type_")]]
    return pd.DataFrame(
        {
            "kcal": raw["total_calories"],
            "mass_g": raw["total_food_weight"],
            "items": ["; ".join(row[pd.notna(row)]) for row in names.to_numpy(dtype=object)],
        }
    )


def load_photos(root: Path) -> pd.DataFrame:
    """List all photos of dishes that have weighed values.

    Args:
        root: Usually ``data/nvreal``.

    Returns:
        One row per photo: ``path``, ``dish_id``, ``kcal``, ``mass_g``, ``items``.

    Raises:
        FileNotFoundError: If no photo is found.
    """
    rows = []
    for path in sorted(root.rglob("*.jpg")):
        match = PHOTO_NAME.fullmatch(path.name)
        if match:
            rows.append({"path": path, "dish_id": int(match.group(1))})
    if not rows:
        raise FileNotFoundError(f"no dish_*.jpg below {root}")
    return pd.DataFrame(rows).join(load_dishes(root), on="dish_id", how="inner")


def score_cnn(photos: pd.DataFrame, model: CalorieNet, device: torch.device) -> pd.DataFrame:
    """Predict every photo and aggregate per dish.

    Args:
        photos: Output of ``load_photos``.
        model: Trained ``rgb`` model.
        device: Torch device.

    Returns:
        Table indexed by ``dish_id`` with the mean prediction ``kcal_cnn``, the first photo's
        prediction ``kcal_cnn_one_photo``, the mean predicted mass ``mass_cnn``, the standard
        deviation between angles ``cnn_view_std`` and the number of photos.
    """
    out = photos.copy()
    preds = []
    for i, path in enumerate(out["path"], 1):
        preds.append(predict_photo(model, path, device))
        if i % 200 == 0:
            logger.info("predicted %d/%d photos", i, len(out))
    out[["pred", "pred_mass"]] = preds
    return out.groupby("dish_id").agg(
        kcal=("kcal", "first"),
        mass_g=("mass_g", "first"),
        items=("items", "first"),
        photos=("pred", "size"),
        kcal_cnn=("pred", "mean"),
        kcal_cnn_one_photo=("pred", "first"),
        mass_cnn=("pred_mass", "mean"),
        cnn_view_std=("pred", "std"),
    )


def sample_dishes(dish_ids: pd.Index, limit: int) -> np.ndarray:
    """Reproducible subset of dishes for the paid LLM calls.

    Args:
        dish_ids: All dish ids.
        limit: Maximum number of dishes.

    Returns:
        Up to ``limit`` ids; a smaller limit is always a subset of a larger one.
    """
    return np.random.default_rng(SEED).permutation(np.sort(dish_ids.to_numpy()))[:limit]


def add_llms(
    table: pd.DataFrame,
    photos: pd.DataFrame,
    estimators: dict[str, tuple[str, Estimator]],
    cache: EstimateCache,
    limit: int,
) -> pd.DataFrame:
    """Ask each LLM about the first photo of a random subset of dishes.

    Args:
        table: Output of ``score_cnn``.
        photos: Output of ``load_photos``.
        estimators: ``{provider: (model_id, callable)}``.
        cache: LLM answer cache.
        limit: Number of dishes (each call costs money).

    Returns:
        Copy of ``table`` with ``kcal_<provider>`` columns, NaN for dishes not asked.
    """
    out = table.copy()
    first = photos.groupby("dish_id")["path"].first()
    for provider, (model_id, call) in estimators.items():
        out[f"kcal_{provider}"] = np.nan
        for dish_id in sample_dishes(out.index, limit):
            est = estimate_photo(first[dish_id], provider, model_id, call, cache)
            out.loc[dish_id, f"kcal_{provider}"] = est.kcal
    return out


def summarise(table: pd.DataFrame, train_kcal: np.ndarray) -> pd.DataFrame:
    """Error per estimator, on all dishes and on those inside the usual training kcal range.

    Estimators that saw only some dishes (LLMs) are additionally compared with the others on
    exactly those dishes.

    Args:
        table: One row per dish with ``kcal`` and ``kcal_*`` columns.
        train_kcal: Calories of the Nutrition5k training dishes.

    Returns:
        One row per subset and estimator: n, MAE, MAE in % of the mean, median APE, bias
        (mean of prediction minus truth) and Spearman correlation.
    """
    df = table.copy()
    df["kcal_train_mean"] = float(np.mean(train_kcal))
    cols = [c for c in df.columns if c.startswith("kcal_")]
    subsets = {
        "all": df,
        "in_train_range": df[df["kcal"] <= np.quantile(train_kcal, TRAIN_RANGE_QUANTILE)],
    }
    partial = df.dropna(subset=cols)
    if 0 < len(partial) < len(df):
        subsets["shared_with_llm"] = partial
    rows = []
    for name, sub in subsets.items():
        for col in cols:
            ok = sub.dropna(subset=[col])
            if ok.empty:
                continue
            err = metrics.errors(ok["kcal"].to_numpy(), ok[col].to_numpy())
            constant = ok[col].nunique() < 2
            rho = float("nan") if constant else ok["kcal"].corr(ok[col], method="spearman")
            bias = float((ok[col] - ok["kcal"]).mean())
            est = {"subset": name, "estimator": col.removeprefix("kcal_")}
            rows.append({**est, **err.__dict__, "bias": bias, "spearman": rho})
    return pd.DataFrame(rows)
