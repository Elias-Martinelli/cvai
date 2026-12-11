"""Load Nutrition5k metadata, official splits and overhead RGB-D images."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DISH_FIELDS = 6  # dish_id, kcal, mass, fat, carb, protein
INGR_FIELDS = 7  # id, name, grams, kcal, fat, carb, protein


@dataclass(frozen=True)
class Dish:
    """One Nutrition5k plate with its measured nutrition."""

    dish_id: str
    kcal: float
    mass_g: float
    fat_g: float
    carb_g: float
    protein_g: float
    ingredients: tuple[str, ...]


def parse_metadata_row(row: list[str]) -> Dish:
    """Parse one row of ``dish_metadata_cafe*.csv`` (variable number of ingredients).

    Args:
        row: Raw CSV fields.

    Returns:
        The parsed dish.

    Raises:
        ValueError: If the row is too short or the ingredient block is incomplete.
    """
    if len(row) < DISH_FIELDS or (len(row) - DISH_FIELDS) % INGR_FIELDS:
        raise ValueError(f"malformed metadata row with {len(row)} fields: {row[:1]}")
    kcal, mass, fat, carb, protein = (float(x) for x in row[1:DISH_FIELDS])
    names = tuple(row[i + 1] for i in range(DISH_FIELDS, len(row), INGR_FIELDS))
    return Dish(row[0], kcal, mass, fat, carb, protein, names)


def load_metadata(root: Path) -> pd.DataFrame:
    """Load dish-level nutrition of both cafeterias.

    Args:
        root: Nutrition5k root (contains ``metadata/``).

    Returns:
        One row per dish, indexed by ``dish_id``; ``ingredients`` is a ``; ``-joined string.
    """
    dishes: list[Dish] = []
    for path in sorted((root / "metadata").glob("dish_metadata_cafe*.csv")):
        with path.open(newline="") as fh:
            dishes += [parse_metadata_row(r) for r in csv.reader(fh) if r]
    df = pd.DataFrame([d.__dict__ for d in dishes])
    df["ingredients"] = df["ingredients"].map("; ".join)
    return df.drop_duplicates("dish_id").set_index("dish_id")


def load_split(root: Path, split: str) -> list[str]:
    """Return dish ids of an official split that have usable overhead RGB-D images on disk.

    Empty files are skipped: the bucket itself holds a 0-byte ``depth_raw.png``
    (dish_1564159636).

    Args:
        root: Nutrition5k root.
        split: ``"train"`` or ``"test"``.

    Returns:
        Dish ids, in file order.

    Raises:
        ValueError: If ``split`` is unknown.
    """
    if split not in {"train", "test"}:
        raise ValueError(f"unknown split {split!r}")
    ids = (root / "dish_ids" / "splits" / f"depth_{split}_ids.txt").read_text().split()
    return [d for d in ids if _usable(overhead_dir(root, d))]


def _usable(folder: Path) -> bool:
    files = [folder / "depth_raw.png", folder / "rgb.png"]
    return all(f.exists() and f.stat().st_size > 0 for f in files)


def overhead_dir(root: Path, dish_id: str) -> Path:
    """Directory holding ``rgb.png`` and ``depth_raw.png`` of a dish."""
    return root / "imagery" / "realsense_overhead" / dish_id


def load_rgb(path: Path) -> np.ndarray:
    """Load an image as ``uint8`` RGB array (HEIC from iPhones works too).

    Args:
        path: Image file.

    Returns:
        Array of shape (H, W, 3).
    """
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def load_depth(path: Path) -> np.ndarray:
    """Load a raw 16-bit depth image.

    Args:
        path: ``depth_raw.png``.

    Returns:
        Float array (H, W) in raw units; 0 means no measurement.
    """
    with Image.open(path) as img:
        return np.asarray(img, dtype=np.float32)
