"""Food segmentation and volume from the overhead depth map.

Geometry follows the Nutrition5k paper (Sec. 4.4): the camera looks straight down,
1 m = 10,000 raw units, and one pixel covers 5.957e-3 cm^2 at the capture plane (35.9 cm).
A few early dishes are stored in millimetres instead of 0.1 mm; ``to_mm`` detects that.

Segmentation fuses colour and depth, no learned model (classic CV from the course: HSV,
morphology, connected components, robust plane fit):

1. Table = far end of the depth histogram; height = table - depth.
2. Plate = convex hull of the largest white (low saturation, bright) raised region.
3. Plate surface = plane fitted to the bare white plate pixels (plates sit tilted on a scale).
4. Food = inside the eroded plate (drops the rim) and either not plate-white or clearly
   above the plate surface (white food such as rice or egg).
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.morphology import convex_hull_image

UNITS_PER_MM = 10.0
PIXEL_AREA_CM2 = 5.957e-3
TABLE_PERCENTILE = 90.0
PLATE_MIN_MM = 10.0
RIM_EROSION_PX = 16
PLANE_ITERATIONS = 5
PLANE_KEEP_MM = 3.0
WHITE_MAX_SATURATION = 0.20
WHITE_MIN_VALUE = 0.25  # shadows on the rim are grey, not food
WHITE_FOOD_MIN_MM = 8.0
MIN_FOOD_PX = 150
MAX_HEIGHT_MM = 150.0  # higher points are sensor noise or the rig, not food


@dataclass(frozen=True)
class DepthResult:
    """Height maps, masks and volume of one dish."""

    height_mm: np.ndarray  # above the table
    above_plate_mm: np.ndarray  # above the fitted plate surface, 0 outside the plate
    plate_mask: np.ndarray
    food_mask: np.ndarray
    volume_ml: float


def to_mm(raw: np.ndarray) -> np.ndarray:
    """Convert raw depth to millimetres; 0 (no reading) becomes NaN.

    Args:
        raw: Raw depth image.

    Returns:
        Depth in mm, NaN where invalid.
    """
    depth = raw.astype(np.float32)
    valid = depth > 0
    if not valid.any():
        return np.full(depth.shape, np.nan, dtype=np.float32)
    # Typical camera-to-table distance is ~400 mm; values around 400 mean the file is in mm.
    scale = 1.0 if np.median(depth[valid]) < 1000 else 1.0 / UNITS_PER_MM
    out = depth * scale
    out[~valid] = np.nan
    return out


def fill_invalid(depth_mm: np.ndarray) -> np.ndarray:
    """Replace NaN pixels with the nearest valid depth (dark or shiny food has no reading).

    Args:
        depth_mm: Depth in mm with NaN holes.

    Returns:
        Depth without NaN; unchanged if nothing is valid.
    """
    invalid = ~np.isfinite(depth_mm)
    if not invalid.any() or invalid.all():
        return depth_mm
    idx = ndimage.distance_transform_edt(invalid, return_distances=False, return_indices=True)
    return depth_mm[tuple(idx)]


def height_above_table(depth_mm: np.ndarray) -> np.ndarray:
    """Height of every pixel above the table surface.

    Args:
        depth_mm: Depth in mm (NaN = invalid).

    Returns:
        Height in mm, clipped to [0, MAX_HEIGHT_MM], 0 where invalid.
    """
    valid = np.isfinite(depth_mm)
    if not valid.any():
        return np.zeros(depth_mm.shape, dtype=np.float32)
    table = np.percentile(depth_mm[valid], TABLE_PERCENTILE)
    height = np.where(valid, table - depth_mm, 0.0)
    return np.clip(height, 0.0, MAX_HEIGHT_MM).astype(np.float32)


def white_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels that look like a white plate: low saturation and bright (HSV rule).

    Args:
        rgb: ``uint8`` RGB image.

    Returns:
        Boolean mask.
    """
    img = rgb.astype(np.float32) / 255.0
    value = img.max(axis=2)
    saturation = np.where(value > 0, (value - img.min(axis=2)) / np.maximum(value, 1e-6), 0.0)
    return (saturation < WHITE_MAX_SATURATION) & (value > WHITE_MIN_VALUE)


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component of a mask.

    Args:
        mask: Boolean mask.

    Returns:
        Mask of the largest component; all False if the input is empty.
    """
    labels, n = ndimage.label(mask)
    if n == 0:
        return np.zeros(mask.shape, dtype=bool)
    sizes = ndimage.sum_labels(mask, labels, index=np.arange(1, n + 1))
    return labels == int(np.argmax(sizes)) + 1


def plate_mask(height_mm: np.ndarray, white: np.ndarray) -> np.ndarray:
    """Plate region: convex hull of the largest raised white area.

    The hull also covers food that reaches the plate edge, which hole filling would miss.

    Args:
        height_mm: Height above the table.
        white: Output of ``white_mask``.

    Returns:
        Boolean mask; all False if no raised white area exists.
    """
    candidate = ndimage.binary_opening(white & (height_mm > PLATE_MIN_MM), iterations=2)
    plate = largest_component(candidate)
    if not plate.any():
        return plate
    return convex_hull_image(plate)


def fit_plate_plane(height_mm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fit z = a*x + b*y + c to the bare plate surface (robust, iterative).

    Args:
        height_mm: Height above the table.
        mask: Pixels that are probably bare plate.

    Returns:
        Plane height for every pixel; a constant plane if the mask is too small.
    """
    ys, xs = np.nonzero(mask)
    if ys.size < 3:
        return np.zeros(height_mm.shape, dtype=np.float32)
    z = height_mm[ys, xs]
    design = np.column_stack([xs, ys, np.ones_like(xs)]).astype(np.float64)
    keep = np.ones(z.shape, dtype=bool)
    coef = np.array([0.0, 0.0, float(np.median(z))])
    for _ in range(PLANE_ITERATIONS):
        if keep.sum() < 3:
            break
        coef, *_ = np.linalg.lstsq(design[keep], z[keep], rcond=None)
        keep = np.abs(z - design @ coef) <= PLANE_KEEP_MM
    yy, xx = np.indices(height_mm.shape)
    return (coef[0] * xx + coef[1] * yy + coef[2]).astype(np.float32)


def _drop_small(mask: np.ndarray) -> np.ndarray:
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum_labels(mask, labels, index=np.arange(1, n + 1))
    return np.isin(labels, np.flatnonzero(sizes >= MIN_FOOD_PX) + 1)


def analyse(raw_depth: np.ndarray, rgb: np.ndarray) -> DepthResult:
    """Segment food with colour + depth and integrate its volume.

    Args:
        raw_depth: Raw depth image as loaded from ``depth_raw.png``.
        rgb: Matching ``uint8`` RGB image of the same size.

    Returns:
        Height maps, plate and food masks, and food volume in ml.

    Raises:
        ValueError: If depth and RGB sizes differ.
    """
    if raw_depth.shape != rgb.shape[:2]:
        raise ValueError(f"depth {raw_depth.shape} and rgb {rgb.shape[:2]} differ")
    height = height_above_table(fill_invalid(to_mm(raw_depth)))
    white = white_mask(rgb)
    plate = plate_mask(height, white)
    inner = ndimage.binary_erosion(plate, iterations=RIM_EROSION_PX)
    plane = fit_plate_plane(height, inner & white)
    above = np.where(inner, np.clip(height - plane, 0.0, None), 0.0).astype(np.float32)
    raw_food = inner & (~white | (above > WHITE_FOOD_MIN_MM))
    food = _drop_small(ndimage.binary_opening(raw_food, iterations=2))
    volume_ml = float(above[food].sum() / 10.0 * PIXEL_AREA_CM2)  # mm -> cm, cm^3 = ml
    return DepthResult(height, above, plate, food, volume_ml)
