"""Error metrics in the form the Nutrition5k paper reports them."""

from dataclasses import dataclass

import numpy as np

# Calorie MAE on the Nutrition5k test set from the paper (Table 3), in kcal and % of mean.
PAPER_KCAL = {
    "always predict the mean": (150.8, 60.2),
    "2D direct prediction": (70.6, 26.1),
    "depth as 4th channel": (47.6, 18.8),
    "volume scalar": (41.3, 16.5),
}
HUMAN_PCT = {"non-nutritionists": 53.0, "nutritionists": 41.0}  # paper, Sec. 5


@dataclass(frozen=True)
class Errors:
    """Absolute and relative errors of a set of estimates."""

    n: int
    mae: float
    mae_pct_of_mean: float  # paper metric: MAE / mean(true)
    median_ape: float  # median of |pred - true| / true, per dish


def errors(true: np.ndarray, pred: np.ndarray) -> Errors:
    """Compute MAE, MAE as % of the mean, and median absolute percentage error.

    Args:
        true: Measured values.
        pred: Estimates, same shape; NaN entries are ignored.

    Returns:
        The error summary.

    Raises:
        ValueError: If shapes differ or no valid pair remains.
    """
    true = np.asarray(true, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if true.shape != pred.shape:
        raise ValueError(f"shape mismatch {true.shape} vs {pred.shape}")
    ok = np.isfinite(true) & np.isfinite(pred)
    if not ok.any():
        raise ValueError("no valid (true, pred) pairs")
    t, p = true[ok], pred[ok]
    abs_err = np.abs(p - t)
    pos = t > 0
    ape = np.median(abs_err[pos] / t[pos]) * 100 if pos.any() else float("nan")
    return Errors(int(ok.sum()), float(abs_err.mean()), float(abs_err.mean() / t.mean() * 100), ape)
