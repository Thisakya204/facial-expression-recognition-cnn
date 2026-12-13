"""
Transfer Learning ResNet-18 Architecture for High-Accuracy Facial Expression Recognition.
"""
from pathlib import Path
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv

from ..data.config import NUM_CLASSES


class TransferFERResNet(nn.Module):
    """
    ImageNet-pretrained ResNet-18 adapted for 1-channel/3-channel facial expression recognition.
    Upscales 48x48 or 96x96 grayscale face ROIs and normalizes with ImageNet statistics.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        input_size: int = 96,
        dropout: float = 0.4,
        pretrained_path: Optional[Union[str, Path]] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.input_size = input_size
        self.mean: torch.Tensor
        self.std: torch.Tensor

        self.backbone = tv.resnet18(weights=None)
        if pretrained_path is not None:
            p = Path(pretrained_path)
            if p.exists():
                state = torch.load(p, map_location="cpu", weights_only=True)
                self.backbone.load_state_dict(state, strict=True)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(256, num_classes),
        )

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def set_backbone_frozen(self, frozen: bool) -> None:
        """Freezes or unfreezes convolutional backbone layers while keeping classifier head trainable."""
        for name, param in self.backbone.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = not frozen

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        if x.size(-1) != self.input_size or x.size(-2) != self.input_size:
            x = F.interpolate(
                x,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )
        x = (x - self.mean) / self.std
        return self.backbone(x)

    def get_num_params(self) -> Tuple[int, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total
