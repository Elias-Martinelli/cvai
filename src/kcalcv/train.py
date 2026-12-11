"""Train a CalorieNet variant on the Nutrition5k train split and score the test split."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from kcalcv import features, metrics
from kcalcv.model import CalorieNet, ModelConfig, to_input, to_scalars

logger = logging.getLogger(__name__)

SEED = 42


def _augment(x: torch.Tensor) -> torch.Tensor:
    # Overhead shots have no "up": flips and 180-degree turns keep the label valid.
    if torch.rand(1).item() < 0.5:
        x = x.flip(3)
    if torch.rand(1).item() < 0.5:
        x = x.flip(2)
    gain = 1.0 + 0.2 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5)
    x[:, :3] = x[:, :3] * gain  # brightness jitter on RGB only
    return x


def _batches(n: int, size: int, rng: np.random.Generator | None) -> list[np.ndarray]:
    order = rng.permutation(n) if rng is not None else np.arange(n)
    return [order[i : i + size] for i in range(0, n, size)]


def _inputs(
    arrays: features.SplitArrays, idx: np.ndarray, config: ModelConfig, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    heights = arrays.food_height[idx] if config.use_depth else None
    x = to_input(arrays.rgb[idx], heights, config).to(device)
    s = to_scalars(arrays.volume_ml[idx], arrays.food_area[idx], config).to(device)
    return x, s


def predict_arrays(
    model: CalorieNet, arrays: features.SplitArrays, device: torch.device, batch: int = 64
) -> np.ndarray:
    """Predict (kcal, mass) for every dish of a split.

    Args:
        model: Trained network.
        arrays: Split inputs.
        device: Torch device.
        batch: Batch size.

    Returns:
        (N, 2) array of kcal and grams.
    """
    model.eval()
    out = []
    with torch.no_grad():
        for idx in _batches(len(arrays.dish_ids), batch, None):
            x, s = _inputs(arrays, idx, model.config, device)
            out.append(model(x, s).float().cpu().numpy())
    scale = np.array([model.config.kcal_scale, model.config.mass_scale])
    return np.clip(np.concatenate(out) * scale, 0.0, None)


def train(
    variant: str,
    root: Path,
    cache_dir: Path,
    out_dir: Path,
    epochs: int = 25,
    batch: int = 32,
    lr: float = 3e-4,
) -> metrics.Errors:
    """Train one variant, save the checkpoint and the test predictions.

    Args:
        variant: One of ``model.VARIANTS``.
        root: Nutrition5k root.
        cache_dir: Feature cache directory.
        out_dir: Where ``<variant>.pt`` and ``<variant>_test.csv`` go.
        epochs: Training epochs.
        batch: Batch size.
        lr: Peak learning rate (AdamW, cosine decay).

    Returns:
        Calorie errors on the official test split.
    """
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = features.load_or_build(root, cache_dir, "train")
    te = features.load_or_build(root, cache_dir, "test")
    config = ModelConfig(
        variant,
        float(tr.kcal.mean()),
        float(tr.mass_g.mean()),
        float(np.percentile(tr.volume_ml, 95)),
    )
    model = CalorieNet(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * len(_batches(len(tr.dish_ids), batch, None))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    target = torch.from_numpy(
        np.stack([tr.kcal / config.kcal_scale, tr.mass_g / config.mass_scale], 1)
    )
    loss_fn = nn.L1Loss()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for idx in _batches(len(tr.dish_ids), batch, rng):
            x, s = _inputs(tr, idx, config, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_fn(model(_augment(x), s).float(), target[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        logger.info(
            "%s epoch %d/%d train L1 %.4f", variant, epoch, epochs, total / len(tr.dish_ids)
        )
    return _save(model, te, device, out_dir)


def _save(
    model: CalorieNet, te: features.SplitArrays, device: torch.device, out_dir: Path
) -> metrics.Errors:
    config = model.config
    pred = predict_arrays(model, te, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": config.to_dict(), "state": model.state_dict()}, out_dir / f"{config.variant}.pt"
    )
    pd.DataFrame(
        {
            "dish_id": te.dish_ids,
            "kcal_true": te.kcal,
            "kcal_pred": pred[:, 0],
            "mass_true": te.mass_g,
            "mass_pred": pred[:, 1],
            "volume_ml": te.volume_ml,
        }
    ).to_csv(out_dir / f"{config.variant}_test.csv", index=False)
    err = metrics.errors(te.kcal, pred[:, 0])
    (out_dir / f"{config.variant}_metrics.json").write_text(json.dumps(err.__dict__, indent=2))
    logger.info(
        "%s test: MAE %.1f kcal (%.1f %% of mean)", config.variant, err.mae, err.mae_pct_of_mean
    )
    return err


def load_model(path: Path, device: torch.device) -> CalorieNet:
    """Load a checkpoint written by ``train``.

    Args:
        path: ``<variant>.pt``.
        device: Torch device.

    Returns:
        The model in eval mode.
    """
    ckpt = torch.load(path, map_location=device)
    model = CalorieNet(ModelConfig(**ckpt["config"]), pretrained=False)
    model.load_state_dict(ckpt["state"])
    return model.to(device).eval()
