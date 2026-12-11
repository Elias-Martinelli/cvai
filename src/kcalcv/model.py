"""CNN that regresses calories and mass from RGB, optionally with food height and volume.

Variants mirror Table 3 of the Nutrition5k paper:
- ``rgb``: 2D direct prediction,
- ``rgbd``: food height map as 4th input channel,
- ``rgb_vol``: RGB plus the volume / area scalars from our segmentation,
- ``rgbd_vol``: both.
"""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HEIGHT_SCALE_MM = 50.0
VARIANTS = ("rgb", "rgbd", "rgb_vol", "rgbd_vol")


@dataclass(frozen=True)
class ModelConfig:
    """Everything needed to rebuild a trained model and its input scaling."""

    variant: str
    kcal_scale: float
    mass_scale: float
    volume_scale: float

    @property
    def use_depth(self) -> bool:
        """Whether the food height map is an input channel."""
        return self.variant in {"rgbd", "rgbd_vol"}

    @property
    def use_volume(self) -> bool:
        """Whether volume and area scalars feed the head."""
        return self.variant in {"rgb_vol", "rgbd_vol"}

    def to_dict(self) -> dict[str, float | str]:
        """Serialisable form for checkpoints."""
        return asdict(self)


class CalorieNet(nn.Module):
    """ResNet-50 backbone with a small regression head for (kcal, mass)."""

    def __init__(self, config: ModelConfig, pretrained: bool = True) -> None:
        """Build the network.

        Args:
            config: Variant and target scaling.
            pretrained: Load ImageNet weights (downloads once).
        """
        super().__init__()
        self.config = config
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        if config.use_depth:
            old = backbone.conv1
            conv = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                conv.weight[:, :3] = old.weight
                conv.weight[:, 3:] = old.weight.mean(dim=1, keepdim=True)
            backbone.conv1 = conv
        n_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        n_extra = 2 if config.use_volume else 0
        self.head = nn.Sequential(
            nn.Linear(n_features + n_extra, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 2)
        )

    def forward(self, image: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """Predict scaled (kcal, mass).

        Args:
            image: (B, 3 or 4, H, W) normalised input.
            scalars: (B, 2) scaled volume and area; ignored unless the variant uses them.

        Returns:
            (B, 2) predictions in units of ``kcal_scale`` / ``mass_scale``.
        """
        feats = self.backbone(image)
        if self.config.use_volume:
            feats = torch.cat([feats, scalars], dim=1)
        return self.head(feats)


def to_input(rgb: np.ndarray, food_height: np.ndarray | None, config: ModelConfig) -> torch.Tensor:
    """Turn uint8 RGB (N, H, W, 3) and optional heights (N, H, W) into a network tensor.

    Args:
        rgb: ``uint8`` images.
        food_height: Food height in mm, required for depth variants.
        config: Model configuration.

    Returns:
        Float tensor (N, C, H, W) on CPU.

    Raises:
        ValueError: If a depth variant gets no height map.
    """
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    x = (x - mean) / std
    if not config.use_depth:
        return x
    if food_height is None:
        raise ValueError(f"variant {config.variant} needs a food height map")
    h = torch.from_numpy(food_height.astype(np.float32)).unsqueeze(1) / HEIGHT_SCALE_MM
    return torch.cat([x, h], dim=1)


def to_scalars(volume_ml: np.ndarray, food_area: np.ndarray, config: ModelConfig) -> torch.Tensor:
    """Scale volume and area for the head.

    Args:
        volume_ml: (N,) food volume.
        food_area: (N,) share of image covered by food.
        config: Model configuration (holds the volume scale).

    Returns:
        (N, 2) float tensor.
    """
    vol = np.log1p(volume_ml) / np.log1p(config.volume_scale)
    return torch.from_numpy(np.stack([vol, food_area * 5.0], axis=1).astype(np.float32))
