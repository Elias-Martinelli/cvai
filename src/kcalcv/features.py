"""Precompute resized images, food height maps and volume features per split.

Depth analysis takes ~0.1 s per dish, so it runs once and is cached as ``.npz``.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from kcalcv import data, depth

logger = logging.getLogger(__name__)

IMG_H, IMG_W = 192, 256  # keeps the 3:4 aspect of the 480x640 overhead frames


@dataclass(frozen=True)
class SplitArrays:
    """Model inputs and targets of one split."""

    dish_ids: np.ndarray  # (N,) str
    rgb: np.ndarray  # (N, H, W, 3) uint8
    food_height: np.ndarray  # (N, H, W) float16, mm above the plate, 0 outside food
    volume_ml: np.ndarray  # (N,) float32
    food_area: np.ndarray  # (N,) float32, share of image pixels
    kcal: np.ndarray  # (N,) float32
    mass_g: np.ndarray  # (N,) float32


def resize_rgb(rgb: np.ndarray) -> np.ndarray:
    """Centre-crop to 4:3 landscape and resize to the model input size.

    Args:
        rgb: ``uint8`` RGB image of any size (e.g. a phone photo).

    Returns:
        ``uint8`` array of shape (IMG_H, IMG_W, 3).
    """
    h, w = rgb.shape[:2]
    if h > w:  # portrait phone photo: rotate so the long side is horizontal
        rgb = np.rot90(rgb)
        h, w = w, h
    target_w = min(w, round(h * IMG_W / IMG_H))
    target_h = min(h, round(target_w * IMG_H / IMG_W))
    top, left = (h - target_h) // 2, (w - target_w) // 2
    crop = np.ascontiguousarray(rgb[top : top + target_h, left : left + target_w])
    # np.array (not asarray): PIL buffers are read-only, which torch.from_numpy warns about.
    return np.array(Image.fromarray(crop).resize((IMG_W, IMG_H), Image.BILINEAR))


def resize_map(values: np.ndarray) -> np.ndarray:
    """Resize a float map (e.g. food height) to the model input size.

    Args:
        values: 2-D float array with the same aspect as the RGB frame.

    Returns:
        ``float32`` array of shape (IMG_H, IMG_W).
    """
    img = Image.fromarray(values.astype(np.float32), mode="F")
    return np.asarray(img.resize((IMG_W, IMG_H), Image.BILINEAR), dtype=np.float32)


def build_split(root: Path, split: str) -> SplitArrays:
    """Run depth analysis on every dish of a split and stack the model inputs.

    Args:
        root: Nutrition5k root.
        split: ``"train"`` or ``"test"``.

    Returns:
        Arrays for all dishes of the split that have metadata.
    """
    meta = data.load_metadata(root)
    ids = [d for d in data.load_split(root, split) if d in meta.index]
    rgbs, heights, volumes, areas = [], [], [], []
    for i, dish_id in enumerate(ids, 1):
        folder = data.overhead_dir(root, dish_id)
        rgb = data.load_rgb(folder / "rgb.png")
        result = depth.analyse(data.load_depth(folder / "depth_raw.png"), rgb)
        food_height = np.where(result.food_mask, result.above_plate_mm, 0.0)
        rgbs.append(resize_rgb(rgb))
        heights.append(resize_map(food_height).astype(np.float16))
        volumes.append(result.volume_ml)
        areas.append(float(result.food_mask.mean()))
        if i % 250 == 0:
            logger.info("%s: %d/%d dishes", split, i, len(ids))
    sel = meta.loc[ids]
    return SplitArrays(
        dish_ids=np.array(ids),
        rgb=np.stack(rgbs),
        food_height=np.stack(heights),
        volume_ml=np.array(volumes, dtype=np.float32),
        food_area=np.array(areas, dtype=np.float32),
        kcal=sel["kcal"].to_numpy(np.float32),
        mass_g=sel["mass_g"].to_numpy(np.float32),
    )


def load_or_build(root: Path, cache_dir: Path, split: str) -> SplitArrays:
    """Load cached split arrays, building and saving them on first use.

    Args:
        root: Nutrition5k root.
        cache_dir: Directory for ``<split>.npz``.
        split: ``"train"`` or ``"test"``.

    Returns:
        The split arrays.
    """
    path = cache_dir / f"{split}.npz"
    if not path.exists():
        logger.info("building feature cache %s (one-off, a few minutes)", path)
        arrays = build_split(root, split)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays.__dict__)
        return arrays
    with np.load(path) as npz:
        return SplitArrays(**{k: npz[k] for k in SplitArrays.__dataclass_fields__})
