"""Single foods vs. whole meals: error of the CNN and a vision LLM by dish complexity.

Complexity is the number of ingredients (Nutrition5k) or of distinct food types (NutritionVerse).
Both models are compared on exactly the dishes the LLM was asked about, using the results that
``llm-bench`` and ``nvreal`` already wrote, so this costs nothing.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no display needed (also on servers)

import matplotlib.pyplot as plt  # noqa: E402 -- the backend must be chosen first
import numpy as np
import pandas as pd

from kcalcv import data

LAB_BINS = ([0, 1, 4, 100], ["1 Zutat", "2–4 Zutaten", "5+ Zutaten"])
PHONE_BINS = ([0, 1, 3, 100], ["1 Sorte", "2–3 Sorten", "4+ Sorten"])
CNN_COLOR, LLM_COLOR = "#1D4ED8", "#E8710A"  # blue as in the slides, orange passes CVD checks
INK, BODY, GRID = "#111827", "#4B5563", "#E5E7EB"


def abs_pct_error(pred: pd.Series, true: pd.Series) -> pd.Series:
    """Absolute error in percent of the true value.

    Args:
        pred: Predictions.
        true: True values (must be > 0).

    Returns:
        ``|pred - true| / true * 100``.
    """
    return (pred - true).abs() / true * 100


def by_group(table: pd.DataFrame, true: str, cnn: str, llm: str) -> pd.DataFrame:
    """Error of both models per complexity group (column ``group``).

    Args:
        table: One row per dish with a categorical ``group`` column.
        true: Column with the weighed kcal.
        cnn: Column with the CNN estimate.
        llm: Column with the LLM estimate.

    Returns:
        One row per group: n, median kcal, median absolute % error of both models, median
        ratio estimate / truth, and the share of dishes where the LLM is closer.
    """
    rows = []
    for group, d in table.groupby("group", observed=True):
        cnn_err, llm_err = abs_pct_error(d[cnn], d[true]), abs_pct_error(d[llm], d[true])
        rows.append(
            {
                "group": group,
                "n": len(d),
                "kcal_median": d[true].median(),
                "cnn_mdape": cnn_err.median(),
                "llm_mdape": llm_err.median(),
                "cnn_ratio": (d[cnn] / d[true]).median(),
                "llm_ratio": (d[llm] / d[true]).median(),
                "llm_closer_pct": (llm_err < cnn_err).mean() * 100,
            }
        )
    return pd.DataFrame(rows)


def lab_table(root: Path, model_dir: Path, runs_dir: Path, provider: str) -> pd.DataFrame:
    """Nutrition5k test dishes the LLM saw, with the photo-only CNN and ingredient groups.

    Args:
        root: Nutrition5k root.
        model_dir: Holds ``rgb_test.csv``.
        runs_dir: Holds ``llm_<provider>.csv``.
        provider: LLM provider name.

    Returns:
        Columns ``kcal_true``, ``cnn``, ``llm``, ``items``, ``group``; dishes with 0 kcal dropped.
    """
    llm = pd.read_csv(runs_dir / f"llm_{provider}.csv").set_index("dish_id")
    cnn = pd.read_csv(model_dir / "rgb_test.csv").set_index("dish_id")
    meta = data.load_metadata(root)
    out = pd.DataFrame({"kcal_true": llm["kcal_true"], "llm": llm["kcal_pred"]})
    out["cnn"] = cnn.loc[out.index, "kcal_pred"]
    out["items"] = meta.loc[out.index, "ingredients"].str.split("; ").map(len)
    out = out[out["kcal_true"] > 0].copy()
    out["group"] = pd.cut(out["items"], LAB_BINS[0], labels=LAB_BINS[1])
    return out


def phone_table(runs_dir: Path, provider: str) -> pd.DataFrame:
    """NutritionVerse dishes the LLM saw, grouped by distinct food types.

    Args:
        runs_dir: Holds ``nvreal_dishes.csv`` with a ``kcal_<provider>`` column.
        provider: LLM provider name.

    Returns:
        The dish table with ``items`` (distinct types) and ``group`` columns.
    """
    table = pd.read_csv(runs_dir / "nvreal_dishes.csv").dropna(subset=[f"kcal_{provider}"])
    table["items"] = table["items"].str.split("; ").map(lambda names: len(set(names)))
    table["group"] = pd.cut(table["items"], PHONE_BINS[0], labels=PHONE_BINS[1])
    return table


def plot(lab: pd.DataFrame, phone: pd.DataFrame, provider: str, out: Path) -> None:
    """Grouped bars: median error of CNN and LLM per group, lab left, phone photos right.

    Args:
        lab: ``by_group`` result for Nutrition5k.
        phone: ``by_group`` result for NutritionVerse.
        provider: LLM name for the legend.
        out: PNG path.
    """
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(16.6, 6.6), dpi=100, sharey=True)
    ymax = max(t[["cnn_mdape", "llm_mdape"]].to_numpy().max() for t in (lab, phone))
    panels = (
        (axes[0], lab, "Labor: Nutrition5k, Foto von oben"),
        (axes[1], phone, "Handyfotos: NutritionVerse"),
    )
    for ax, t, title in panels:
        x, w = np.arange(len(t)), 0.36
        for off, col, color, name in (
            (-0.19, "cnn_mdape", CNN_COLOR, "CNN"),
            (0.19, "llm_mdape", LLM_COLOR, provider.capitalize()),
        ):
            bars = ax.bar(x + off, t[col], w, color=color, label=name, zorder=3)
            for bar, value in zip(bars, t[col], strict=True):
                ax.text(
                    bar.get_x() + w / 2,
                    value + ymax * 0.015,
                    f"{value:.0f} %",
                    ha="center",
                    va="bottom",
                    fontsize=22,
                )
        ax.set_xticks(x, [f"{g}\nn = {n}" for g, n in zip(t["group"], t["n"], strict=True)])
        ax.set_title(title, loc="left", fontsize=26, pad=16)
        ax.grid(axis="y", color=GRID, zorder=0)
        ax.tick_params(length=0, colors=BODY)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#9CA3AF")
    axes[0].set_ylabel("Median-Fehler in %", color=BODY)
    axes[0].set_ylim(0, ymax * 1.15)
    axes[0].legend(frameon=False, loc="upper left", fontsize=22)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def run(root: Path, model_dir: Path, runs_dir: Path, provider: str) -> pd.DataFrame:
    """Write ``<provider>_by_complexity.csv`` and ``.png`` to ``runs_dir``.

    Args:
        root: Nutrition5k root.
        model_dir: Holds ``rgb_test.csv``.
        runs_dir: Holds the LLM and NutritionVerse results; output goes here too.
        provider: LLM provider that was benchmarked on both sets.

    Returns:
        Both group tables, with a ``set`` column.
    """
    lab = by_group(lab_table(root, model_dir, runs_dir, provider), "kcal_true", "cnn", "llm")
    phone = by_group(phone_table(runs_dir, provider), "kcal", "kcal_cnn", f"kcal_{provider}")
    plot(lab, phone, provider, runs_dir / f"{provider}_by_complexity.png")
    both = pd.concat([lab.assign(set="nutrition5k"), phone.assign(set="nutritionverse")])
    both.to_csv(runs_dir / f"{provider}_by_complexity.csv", index=False)
    return both
