"""Grad-CAM for the calorie regressor: which image regions drive the kcal estimate?

Grad-CAM (Selvaraju et al., 2017) weights the last convolutional feature maps (ResNet
``layer4``) by the spatially averaged gradient of the kcal output, keeps the positive part
and upsamples it to the input size.
"""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from kcalcv.model import CalorieNet

KCAL_OUTPUT = 0


def grad_cam(model: CalorieNet, image: torch.Tensor, scalars: torch.Tensor) -> np.ndarray:
    """Grad-CAM heatmap of the kcal output for one input.

    Args:
        model: Trained network (any variant).
        image: (1, C, H, W) network input on the model's device.
        scalars: (1, 2) scalar input on the model's device.

    Returns:
        Float array (H, W) in [0, 1]; all zeros if no region increases the estimate.
    """
    store: dict[str, torch.Tensor] = {}

    def keep(_module: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        out.retain_grad()
        store["act"] = out

    handle = model.backbone.layer4.register_forward_hook(keep)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = model(image, scalars)
            out[0, KCAL_OUTPUT].backward()
    finally:
        handle.remove()
    act = store["act"]
    weights = act.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=image.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().float().cpu().numpy()
    peak = cam.max()
    return cam / peak if peak > 0 else np.zeros_like(cam)


def colormap(values: np.ndarray) -> np.ndarray:
    """Blue-to-red colour map for values in [0, 1].

    Args:
        values: (H, W) floats.

    Returns:
        (H, W, 3) ``uint8`` image.
    """
    v = np.clip(values, 0.0, 1.0)
    rgb = np.stack(
        [
            np.clip(1.5 - np.abs(4 * v - 3), 0, 1),
            np.clip(1.5 - np.abs(4 * v - 2), 0, 1),
            np.clip(1.5 - np.abs(4 * v - 1), 0, 1),
        ],
        axis=-1,
    )
    return (rgb * 255).astype(np.uint8)


def overlay_cam(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a heatmap over the photo (same height and width).

    Args:
        rgb: ``uint8`` RGB image.
        cam: (H, W) heatmap in [0, 1].
        alpha: Heatmap opacity.

    Returns:
        ``uint8`` RGB image.

    Raises:
        ValueError: If the sizes differ.
    """
    if rgb.shape[:2] != cam.shape:
        raise ValueError(f"image {rgb.shape[:2]} and heatmap {cam.shape} differ")
    blend = (1 - alpha) * rgb.astype(np.float32) + alpha * colormap(cam).astype(np.float32)
    return blend.clip(0, 255).astype(np.uint8)


@dataclass(frozen=True)
class FocusStats:
    """How much of the Grad-CAM mass falls on the food."""

    cam_on_food: float  # share of heatmap mass inside the food mask
    food_area: float  # share of pixels that are food (what a uniform heatmap would give)


def focus(cam: np.ndarray, food_mask: np.ndarray) -> FocusStats:
    """Share of heatmap mass on the food, compared with the food's share of the image.

    Args:
        cam: (H, W) heatmap in [0, 1].
        food_mask: (H, W) boolean mask from the depth segmentation.

    Returns:
        The two shares; ``cam_on_food`` is NaN for an all-zero heatmap.

    Raises:
        ValueError: If the shapes differ.
    """
    if cam.shape != food_mask.shape:
        raise ValueError(f"heatmap {cam.shape} and mask {food_mask.shape} differ")
    total = float(cam.sum())
    on_food = float(cam[food_mask].sum() / total) if total > 0 else float("nan")
    return FocusStats(on_food, float(food_mask.mean()))


def label(img: np.ndarray, text: str) -> np.ndarray:
    """Write a caption into the top-left corner of an image.

    Args:
        img: ``uint8`` RGB image.
        text: Caption.

    Returns:
        A captioned copy.
    """
    pil = Image.fromarray(img.copy())
    draw = ImageDraw.Draw(pil)
    box = draw.textbbox((4, 4), text)
    draw.rectangle((box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2), fill=(0, 0, 0))
    draw.text((4, 4), text, fill=(255, 255, 255))
    return np.asarray(pil)
