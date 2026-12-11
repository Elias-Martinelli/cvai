"""Your own dishes: phone photo + weighed kcal, scored by the CNN and the vision LLMs.

Layout (all under ``data/own/``, git-ignored):
- ``photos/``: one top-down photo per dish (JPEG, PNG or iPhone HEIC),
- ``dishes.csv``: ``image,name,mass_g,kcal,notes`` with the measured values.
"""

import csv
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kcalcv import features, metrics
from kcalcv.data import load_rgb
from kcalcv.llm import EstimateCache, Estimator, estimate_photo
from kcalcv.model import CalorieNet, to_input, to_scalars

logger = logging.getLogger(__name__)

COLUMNS = ["image", "name", "mass_g", "kcal", "notes"]


def init_own(own_dir: Path) -> Path:
    """Create ``photos/`` and an empty ``dishes.csv`` (never overwrites).

    Args:
        own_dir: Usually ``data/own``.

    Returns:
        Path of ``dishes.csv``.
    """
    (own_dir / "photos").mkdir(parents=True, exist_ok=True)
    table = own_dir / "dishes.csv"
    if not table.exists():
        with table.open("w", newline="") as fh:
            csv.writer(fh).writerow(COLUMNS)
    return table


def load_own(own_dir: Path) -> pd.DataFrame:
    """Read ``dishes.csv`` and check that every photo exists.

    Args:
        own_dir: Usually ``data/own``.

    Returns:
        The table with an extra ``path`` column.

    Raises:
        FileNotFoundError: If the table or a listed photo is missing.
        ValueError: If required columns are missing.
    """
    table = own_dir / "dishes.csv"
    if not table.exists():
        raise FileNotFoundError(f"{table} missing, run `uv run kcalcv own-init` first")
    df = pd.read_csv(table)
    missing_cols = {"image", "kcal"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"dishes.csv lacks columns {sorted(missing_cols)}")
    df["path"] = [own_dir / "photos" / str(name) for name in df["image"]]
    missing = [str(p) for p in df["path"] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"photos listed in dishes.csv not found: {missing}")
    return df


def predict_photo(model: CalorieNet, path: Path, device: torch.device) -> tuple[float, float]:
    """Predict (kcal, mass) from a single RGB photo with an RGB-only model.

    Args:
        model: A trained ``rgb`` variant.
        path: Photo file.
        device: Torch device.

    Returns:
        (kcal, grams).

    Raises:
        ValueError: If the model needs depth or volume input.
    """
    cfg = model.config
    if cfg.use_depth or cfg.use_volume:
        raise ValueError(f"variant {cfg.variant} needs depth; phone photos only work with 'rgb'")
    rgb = features.resize_rgb(load_rgb(path))[None]
    zeros = np.zeros(1, dtype=np.float32)
    with torch.no_grad():
        out = model(to_input(rgb, None, cfg).to(device), to_scalars(zeros, zeros, cfg).to(device))
    kcal, mass = out[0].float().cpu().numpy() * [cfg.kcal_scale, cfg.mass_scale]
    return max(float(kcal), 0.0), max(float(mass), 0.0)


def score_own(
    own_dir: Path,
    model: CalorieNet | None,
    device: torch.device,
    estimators: dict[str, tuple[str, Estimator]],
    cache: EstimateCache,
) -> pd.DataFrame:
    """Estimate every own dish with the CNN and each LLM.

    Args:
        own_dir: Usually ``data/own``.
        model: Trained ``rgb`` model, or None to skip the CNN.
        device: Torch device.
        estimators: ``{provider: (model_id, callable)}``.
        cache: LLM answer cache.

    Returns:
        One row per dish with ``kcal_<source>`` columns.
    """
    df = load_own(own_dir)
    if model is not None:
        df["kcal_cnn"] = [predict_photo(model, p, device)[0] for p in df["path"]]
    for provider, (model_id, call) in estimators.items():
        answers = [estimate_photo(p, provider, model_id, call, cache) for p in df["path"]]
        df[f"kcal_{provider}"] = [a.kcal for a in answers]
        df[f"dish_{provider}"] = [a.dish for a in answers]
    return df.drop(columns="path")


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Error per estimator against the weighed kcal.

    Args:
        df: Output of ``score_own``.

    Returns:
        One row per estimator with MAE and median APE.
    """
    rows = []
    for col in [c for c in df.columns if c.startswith("kcal_")]:
        err = metrics.errors(df["kcal"].to_numpy(), df[col].to_numpy())
        rows.append({"estimator": col.removeprefix("kcal_"), **err.__dict__})
    return pd.DataFrame(rows)
