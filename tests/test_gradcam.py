import numpy as np
import pytest
import torch

from kcalcv import gradcam
from kcalcv.model import CalorieNet, ModelConfig, to_input, to_scalars


@pytest.mark.parametrize("variant", ["rgb", "rgbd_vol"])
def test_grad_cam_shape_and_range(variant: str) -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(variant, 200.0, 200.0, 500.0)
    net = CalorieNet(cfg, pretrained=False)
    rgb = np.random.default_rng(0).integers(0, 255, (1, 64, 96, 3), dtype=np.uint8)
    height = np.zeros((1, 64, 96), dtype=np.float16)
    cam = gradcam.grad_cam(net, to_input(rgb, height, cfg), to_scalars(np.ones(1), np.ones(1), cfg))
    assert cam.shape == (64, 96)
    assert cam.min() >= 0.0
    assert cam.max() <= 1.0


def test_overlay_cam_checks_size() -> None:
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    assert gradcam.overlay_cam(rgb, np.ones((4, 6))).shape == (4, 6, 3)
    with pytest.raises(ValueError):
        gradcam.overlay_cam(rgb, np.ones((3, 6)))


def test_focus_counts_mass_on_food() -> None:
    cam = np.zeros((4, 4))
    cam[:2] = 1.0
    mask = np.zeros((4, 4), dtype=bool)
    mask[0] = True
    stats = gradcam.focus(cam, mask)
    assert stats.cam_on_food == pytest.approx(0.5)
    assert stats.food_area == pytest.approx(0.25)


def test_focus_handles_empty_heatmap() -> None:
    stats = gradcam.focus(np.zeros((2, 2)), np.ones((2, 2), dtype=bool))
    assert np.isnan(stats.cam_on_food)


def test_colormap_ends_are_blue_and_red() -> None:
    cmap = gradcam.colormap(np.array([[0.0, 1.0]]))
    assert cmap[0, 0, 2] > cmap[0, 0, 0]  # low = blue
    assert cmap[0, 1, 0] > cmap[0, 1, 2]  # high = red
