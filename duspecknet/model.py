import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeckleAwareStem(nn.Module):
    def __init__(self, in_channels=3, out_channels=32):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels, out_channels // 4),
            nn.ReLU(),
            nn.Linear(out_channels // 4, out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = F.relu(self.bn(self.pointwise(self.depthwise(x))))
        return x * self.channel_att(x).view(x.size(0), -1, 1, 1)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x).view(x.size(0), -1, 1, 1)


class MBConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=6):
        super().__init__()
        hidden = in_channels * expand_ratio
        self.use_residual = stride == 1 and in_channels == out_channels
        layers = []
        if expand_ratio != 1:
            layers += [nn.Conv2d(in_channels, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.SiLU()]
        layers += [
            nn.Conv2d(hidden, hidden, 3, stride=stride, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(),
            SEBlock(hidden),
            nn.Conv2d(hidden, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_residual else out


class DUSpeckNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = SpeckleAwareStem(3, 32)
        self.stage1 = nn.Sequential(MBConvBlock(32, 32, expand_ratio=1), MBConvBlock(32, 24))
        self.down1 = nn.Conv2d(24, 24, 3, stride=2, padding=1, bias=False)
        self.stage2 = nn.Sequential(MBConvBlock(24, 40), MBConvBlock(40, 40))
        self.down2 = nn.Conv2d(40, 40, 3, stride=2, padding=1, bias=False)
        self.stage3 = nn.Sequential(MBConvBlock(40, 80), MBConvBlock(80, 80), MBConvBlock(80, 80))
        self.down3 = nn.Conv2d(80, 80, 3, stride=2, padding=1, bias=False)
        self.stage4 = nn.Sequential(MBConvBlock(80, 112), MBConvBlock(112, 112), MBConvBlock(112, 112))
        self.down4 = nn.Conv2d(112, 112, 3, stride=2, padding=1, bias=False)
        self.stage5 = nn.Sequential(MBConvBlock(112, 192), MBConvBlock(192, 192),
                                    MBConvBlock(192, 192), MBConvBlock(192, 192))
        self.out_channels = 192

    def forward(self, x):
        f1 = self.stem(x)
        f2 = self.stage1(f1)
        f3 = self.stage2(self.down1(f2))
        f4 = self.stage3(self.down2(f3))
        f5 = self.stage5(self.down4(self.stage4(self.down3(f4))))
        return [x, f1, f2, f3, f4, f5]


class SpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, 7, padding=3, bias=False)

    def forward(self, x):
        return x * torch.sigmoid(self.conv(x))


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.spatial_att = SpatialAttention(out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.spatial_att(self.conv(torch.cat([x, skip], dim=1)))


class SpatialAttentionDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.d4 = DecoderBlock(192, 80, 128)
        self.d3 = DecoderBlock(128, 40, 64)
        self.d2 = DecoderBlock(64, 24, 32)
        self.d1 = DecoderBlock(32, 32, 16)

    def forward(self, features):
        _, f1, f2, f3, f4, f5 = features
        return self.d1(self.d2(self.d3(self.d4(f5, f4), f3), f2), f1)


class TemperatureScaledHead(nn.Module):
    def __init__(self, in_channels=192, num_classes=2, dropout_p=0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout1 = nn.Dropout(p=dropout_p)
        self.fc1 = nn.Linear(in_channels, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(p=dropout_p)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.dropout3 = nn.Dropout(p=dropout_p)
        self.fc3 = nn.Linear(128, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        x = self.pool(x).flatten(1)
        x = self.dropout1(x)
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout2(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout3(x)
        return self.fc3(x) / self.temperature.clamp(min=0.1)


class DUSpeckNet(nn.Module):
    def __init__(self, num_classes=2, dropout_p=0.3, segmentation=True):
        super().__init__()
        self.segmentation = segmentation
        self.encoder = DUSpeckNetEncoder()
        if segmentation:
            self.decoder = SpatialAttentionDecoder()
            self.seg_head = nn.Conv2d(16, 1, 1)
        self.cls_head = TemperatureScaledHead(self.encoder.out_channels, num_classes, dropout_p)

    def forward(self, x):
        features = self.encoder(x)
        cls = self.cls_head(features[-1])
        if not self.segmentation:
            return cls
        seg = self.seg_head(self.decoder(features))
        seg = F.interpolate(seg, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return seg, cls


def build_model(cfg, num_classes, weights_dir=None, pretrained=None):
    m = cfg["model"]
    return DUSpeckNet(num_classes, m.get("dropout", 0.3), bool(m.get("segmentation", False)))
