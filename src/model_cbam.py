
import torch
import torch.nn as nn
from src.model import get_model


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)

        self.pool_avg = nn.AdaptiveAvgPool2d(1)
        self.pool_max = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attention = self.mlp(self.pool_avg(x))
        attention += self.mlp(self.pool_max(x))
        return x * self.sigmoid(attention)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1, kernel_size=7, padding=3, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        maximum = torch.max(x, dim=1, keepdim=True)[0]
        attention = self.conv(torch.cat([avg, maximum], dim=1))
        return x * self.sigmoid(attention)


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, x):
        return self.spatial(self.channel(x))


class EfficientNetB4CBAM(nn.Module):
    def __init__(self, num_classes=3, checkpoint=None):
        super().__init__()

        self.backbone = get_model(num_classes)

        if checkpoint is not None:
            state = torch.load(
                checkpoint, map_location="cpu", weights_only=True
            )
            self.backbone.load_state_dict(state, strict=True)

        channels = self.backbone.classifier[1].in_features
        self.cbam = CBAM(channels)

    def forward(self, x):
        x = self.backbone.features(x)
        x = self.cbam(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        return self.backbone.classifier(x)
