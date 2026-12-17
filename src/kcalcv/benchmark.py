"""Vision LLMs on the Nutrition5k test split, and a combined results table."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from kcalcv import data, metrics
from kcalcv.llm import EstimateCache, Estimator, estimate_photo

logger = logging.getLogger(__name__)

SEED = 42


def test_sample(root: Path, limit: int | None) -> list[str]:
    """Fixed random subset of the test split (same dishes for every model).

    Args:
        root: Nutrition5k root.
        limit: Number of dishes, or None for all.

    Returns:
        Dish ids.
    """
    ids = data.load_split(root, "test")
    order = np.random.default_rng(SEED).permutation(len(ids))
    picked = [ids[i] for i in order]
    return picked if limit is None else picked[:limit]


def run_llm(
    root: Path,
    provider: str,
    model_id: str,
    call: Estimator,
    cache: EstimateCache,
    limit: int | None,
    with_mass: bool = False,
) -> pd.DataFrame:
    """Ask a vision LLM about test dishes.

    Args:
        root: Nutrition5k root.
        provider: ``claude``, ``openai`` or ``deepseek``.
        model_id: Model id (for the cache key).
        call: Provider estimator.
        cache: Answer cache.
        limit: Number of test dishes.
        with_mass: Tell the model the true total mass (portion-independent setting).

    Returns:
        One row per dish with true and estimated kcal / mass.
    """
    meta = data.load_metadata(root)
    rows = []
    for i, dish_id in enumerate(test_sample(root, limit), 1):
        true = meta.loc[dish_id]
        context = f"The total food mass is {true.mass_g:.0f} g." if with_mass else None
        photo = data.overhead_dir(root, dish_id) / "rgb.png"
        est = estimate_photo(photo, provider, model_id, call, cache, context)
        rows.append(
            {
                "dish_id": dish_id,
                "kcal_true": true.kcal,
                "kcal_pred": est.kcal,
                "mass_true": true.mass_g,
                "mass_pred": est.mass_g,
                "dish": est.dish,
                "ingredients_true": true.ingredients,
            }
        )
        if i % 20 == 0:
            logger.info("%s: %d dishes done", provider, i)
    return pd.DataFrame(rows)


def _kcal_errors(df: pd.DataFrame) -> metrics.Errors:
    return metrics.errors(df["kcal_true"].to_numpy(), df["kcal_pred"].to_numpy())


def report(model_dir: Path, runs_dir: Path) -> str:
    """Markdown table: paper references, our CNN variants and the LLMs.

    LLMs usually see a subset of the test split, so every row is also scored on the
    dishes that all LLM runs share.

    Args:
        model_dir: Holds ``<variant>_test.csv``.
        runs_dir: Holds ``llm_<name>.csv``.

    Returns:
        Markdown text.
    """
    results = {
        p.stem.removesuffix("_test"): pd.read_csv(p) for p in sorted(model_dir.glob("*_test.csv"))
    }
    results |= {p.stem: pd.read_csv(p) for p in sorted(runs_dir.glob("llm_*.csv"))}
    llm_sets = [set(df["dish_id"]) for name, df in results.items() if name.startswith("llm_")]
    shared = set.intersection(*llm_sets) if llm_sets else None
    lines = [
        "| Estimator | n | MAE kcal | MAE % of mean | median APE % | MAE kcal (shared n) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, df in results.items():
        err = _kcal_errors(df)
        sub = ""
        if shared:
            s = df[df["dish_id"].isin(shared)]
            sub = f"{_kcal_errors(s).mae:.1f} ({len(s)})"
        cells = [name, err.n, f"{err.mae:.1f}", f"{err.mae_pct_of_mean:.1f}"]
        cells += [f"{err.median_ape:.1f}", sub]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    lines += ["", "Paper (Nutrition5k test set, Table 3):", ""]
    lines += [f"- {k}: {mae} kcal / {pct} %" for k, (mae, pct) in metrics.PAPER_KCAL.items()]
    lines += [f"- humans, {k}: {v} % (paper, Sec. 5)" for k, v in metrics.HUMAN_PCT.items()]
    return "\n".join(lines)
