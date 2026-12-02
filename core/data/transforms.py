import albumentations as A
from albumentations.pytorch import ToTensorV2

from .us_augment import acoustic_shadowing, gain_variation


def _tail(a):
    return [A.Normalize(mean=tuple(a["mean"]), std=tuple(a["std"])), ToTensorV2()]


def _fit(size):
    return [A.PadIfNeeded(min_height=size, min_width=size, border_mode=0, p=1.0),
            A.CenterCrop(height=size, width=size, p=1.0)]


def val_transforms(cfg):
    size = cfg["model"]["img_size"]
    return A.Compose([A.Resize(size, size)] + _tail(cfg["augment"]))


def usaug_transforms(cfg):
    a = cfg["augment"]
    size = cfg["model"]["img_size"]
    beta, low, high = tuple(a["shadow_beta"]), tuple(a["gain_low"]), tuple(a["gain_high"])
    return A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=a["hflip_p"]),
        A.Rotate(limit=a["rotate_limit"], p=a["rotate_p"]),
        A.RandomScale(scale_limit=a["scale_limit"], p=a["scale_p"]),
        *_fit(size),
        A.RandomBrightnessContrast(p=a["brightness_contrast_p"]),
        A.OneOf([
            A.GaussNoise(std_range=tuple(a["speckle_std_range"]), p=1.0),
            A.MultiplicativeNoise(multiplier=tuple(a["speckle_multiplier"]), p=1.0),
        ], p=a["speckle_p"]),
        A.Lambda(image=lambda img, **k: acoustic_shadowing(img, beta), p=a["shadow_p"]),
        A.Lambda(image=lambda img, **k: gain_variation(img, low, high), p=a["gain_p"]),
        *_tail(a),
    ])


def train_transforms(cfg):
    mode = cfg["augment"]["mode"]
    if mode == "usaug":
        return usaug_transforms(cfg)
    if mode == "baseline":
        return val_transforms(cfg)
    raise ValueError(f"Unknown augment.mode: {mode}")


def tta_transforms(cfg):
    size = cfg["model"]["img_size"]
    a = cfg["augment"]

    def make(ops):
        return A.Compose([A.Resize(size, size)] + ops + _fit(size) + _tail(a))

    return [
        make([A.HorizontalFlip(p=1.0)]),
        make([A.Rotate(limit=(90, 90), p=1.0)]),
        make([A.Rotate(limit=(180, 180), p=1.0)]),
        make([A.Rotate(limit=(270, 270), p=1.0)]),
        make([A.RandomScale(scale_limit=(-0.1, -0.1), p=1.0)]),
        make([A.RandomScale(scale_limit=(0.1, 0.1), p=1.0)]),
        val_transforms(cfg),
    ]
