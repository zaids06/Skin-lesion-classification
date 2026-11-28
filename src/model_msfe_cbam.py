"""EfficientNet-B4 + lightweight multi-scale features + CBAM.

Place this file at src/model_msfe_cbam.py in the project.
The original src/model_cbam.py and its checkpoints remain unchanged.
"""

import torch
import torch.nn as nn

from src.model_cbam import EfficientNetB4CBAM


class MultiScaleFeatureExtraction(nn.Module):
    """Residual multi-scale depthwise features with a bottleneck.

    Three branches see different receptive fields (3x3, 5x5, and
    dilated 3x3). The zero-initialized projection initially makes
    this module an identity, preserving a loaded CBAM model's outputs.
    """

    def __init__(self, channels: int, hidden_channels: int = 256):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.branches = nn.ModuleList([
            self._branch(hidden_channels, kernel_size=3, dilation=1),
            self._branch(hidden_channels, kernel_size=5, dilation=1),
            self._branch(hidden_channels, kernel_size=3, dilation=2),
        ])
        self.project = nn.Conv2d(hidden_channels * 3, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    @staticmethod
    def _branch(channels: int, kernel_size: int, dilation: int) -> nn.Module:
        padding = dilation * (kernel_size - 1) // 2
        return nn.Sequential(
            nn.Conv2d(
                channels, channels, kernel_size=kernel_size,
                padding=padding, dilation=dilation,
                groups=channels, bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduced = self.reduce(x)
        extracted = torch.cat([branch(reduced) for branch in self.branches], dim=1)
        return x + self.project(extracted)


class EfficientNetB4MSFECBAM(EfficientNetB4CBAM):
    """EfficientNet-B4 -> MSFE -> CBAM -> pooled classifier."""

    def __init__(self, num_classes: int = 3, cbam_checkpoint=None):
        super().__init__(num_classes=num_classes, checkpoint=None)
        channels = self.backbone.classifier[1].in_features
        self.msfe = MultiScaleFeatureExtraction(channels)

        if cbam_checkpoint is not None:
            state = torch.load(cbam_checkpoint, map_location="cpu", weights_only=True)
            # strict=False is intentional only for new MSFE parameters.
            # Validate that the checkpoint is a full CBAM model checkpoint.
            compatible = self.load_state_dict(state, strict=False)
            expected_missing = {f"msfe.{name}" for name, _ in self.msfe.named_parameters()}
            expected_missing.update(
                f"msfe.{name}" for name, _ in self.msfe.named_buffers()
                if not name.endswith("num_batches_tracked")
            )
            if compatible.unexpected_keys or set(compatible.missing_keys) != expected_missing:
                raise RuntimeError(
                    "CBAM checkpoint structure mismatch: "
                    f"missing={compatible.missing_keys}, "
                    f"unexpected={compatible.unexpected_keys}"
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.features(x)
        x = self.msfe(x)
        x = self.cbam(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        return self.backbone.classifier(x)
