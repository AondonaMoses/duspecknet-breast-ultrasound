import os

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.encoders import get_encoder

HEAD_PREFIX = {"efficientnet-b3": "_fc.", "resnet34": "fc.", "resnet50": "fc."}
DECODER_CHANNELS = (256, 128, 64, 32, 16)


class ClassificationHead(nn.Module):
    def __init__(self, in_channels, num_classes=2, dropout_p=0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout1 = nn.Dropout(p=dropout_p)
        self.fc1 = nn.Linear(in_channels, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.dropout2 = nn.Dropout(p=dropout_p)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dropout3 = nn.Dropout(p=dropout_p)
        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.dropout4 = nn.Dropout(p=dropout_p)
        self.fc4 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(x).flatten(1)
        x = self.dropout1(x)
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout2(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout3(x)
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout4(x)
        return self.fc4(x)


class EncoderOnly(nn.Module):
    def __init__(self, encoder_name):
        super().__init__()
        self.encoder = get_encoder(encoder_name, in_channels=3, depth=5, weights=None)


class DualTaskModel(nn.Module):
    def __init__(self, encoder_name, num_classes=2, dropout_p=0.3, segmentation=True):
        super().__init__()
        self.segmentation = segmentation
        if segmentation:
            self.segmentation_model = smp.Unet(encoder_name=encoder_name, encoder_weights=None, encoder_depth=5,
                                               decoder_channels=DECODER_CHANNELS, in_channels=3, classes=1,
                                               activation=None)
        else:
            self.segmentation_model = EncoderOnly(encoder_name)
        self.classification_head = ClassificationHead(self.encoder.out_channels[-1], num_classes, dropout_p)

    @property
    def encoder(self):
        return self.segmentation_model.encoder

    def _decode(self, features):
        try:
            out = self.segmentation_model.decoder(features)
        except TypeError:
            out = self.segmentation_model.decoder(*features)
        return self.segmentation_model.segmentation_head(out)

    def forward(self, x):
        features = self.encoder(x)
        cls = self.classification_head(features[-1])
        if not self.segmentation:
            return cls
        return self._decode(features), cls


def load_imagenet(encoder, encoder_name, path=None):
    if path is None:
        reference = get_encoder(encoder_name, in_channels=3, depth=5, weights="imagenet")
        encoder.load_state_dict(reference.state_dict(), strict=True)
        return
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Pretrained weights not found: {path}")
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    prefix = HEAD_PREFIX[encoder_name]
    encoder.load_state_dict({k: v for k, v in sd.items() if not k.startswith(prefix)}, strict=True)


def build_model(cfg, num_classes, weights_dir=None, pretrained=None):
    m = cfg["model"]
    model = DualTaskModel(m["encoder"], num_classes, m.get("dropout", 0.3), bool(m.get("segmentation", False)))
    use_pretrained = m.get("pretrained", True) if pretrained is None else pretrained
    if use_pretrained:
        path = os.path.join(weights_dir, m["weights_file"]) if weights_dir else None
        load_imagenet(model.encoder, m["encoder"], path)
    return model
