import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .transforms import train_transforms, val_transforms


def _resolve(path, root):
    return path if os.path.isabs(path) else os.path.join(root, path)


def use_masks(cfg):
    return bool(cfg["model"].get("segmentation")) and bool(cfg["data"].get("mask_col"))


class UltrasoundDataset(Dataset):
    def __init__(self, paths, targets, image_dir, transform, mask_paths=None, mask_dir=None, mask_threshold=127):
        self.paths = paths
        self.targets = targets
        self.image_dir = image_dir
        self.transform = transform
        self.mask_paths = mask_paths
        self.mask_dir = mask_dir
        self.mask_threshold = mask_threshold

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = np.array(Image.open(_resolve(self.paths[i], self.image_dir)).convert("RGB"))
        item = {"label": self.targets[i], "index": i}
        if self.mask_paths is None:
            item["image"] = self.transform(image=img)["image"]
            return item
        mask = np.array(Image.open(_resolve(self.mask_paths[i], self.mask_dir)).convert("L"))
        mask = (mask > self.mask_threshold).astype(np.float32)
        out = self.transform(image=img, mask=mask)
        item["image"] = out["image"]
        item["mask"] = torch.as_tensor(out["mask"], dtype=torch.float32).unsqueeze(0)
        return item


def read_table(cfg, data_root):
    d = cfg["data"]
    df = pd.read_csv(_resolve(d["csv"], data_root))
    for col in (d["path_col"], d["label_col"]):
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not in {d['csv']}; columns are {list(df.columns)}")
    df[d["label_col"]] = df[d["label_col"]].astype(str).str.strip().str.lower()
    image_dir = _resolve(d["image_dir"], data_root)
    classes = d.get("classes") or sorted(df[d["label_col"]].unique().tolist())
    unknown = set(df[d["label_col"]].unique()) - set(classes)
    if unknown:
        raise ValueError(f"Labels not in classes {classes}: {sorted(unknown)}")
    return df, image_dir, classes


def encode_targets(df, cfg, classes):
    index = {c: i for i, c in enumerate(classes)}
    return df[cfg["data"]["label_col"]].map(index).values.astype(np.int64)


def make_loader(cfg, part, image_dir, classes, transform, train, data_root=None):
    d = cfg["data"]
    kwargs = {}
    if use_masks(cfg):
        kwargs = dict(mask_paths=part[d["mask_col"]].tolist(),
                      mask_dir=_resolve(d["mask_dir"] or d["image_dir"], data_root or ""),
                      mask_threshold=d["mask_threshold"])
    ds = UltrasoundDataset(part[d["path_col"]].tolist(), encode_targets(part, cfg, classes), image_dir,
                           transform, **kwargs)
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=train, drop_last=train,
                      num_workers=d["num_workers"], pin_memory=d["pin_memory"],
                      persistent_workers=d["num_workers"] > 0)


def build_loaders(cfg, data_root, splits=("train", "val", "test"), classes=None):
    df, image_dir, found = read_table(cfg, data_root)
    classes = classes or found
    d = cfg["data"]
    if use_masks(cfg) and d["mask_col"] not in df.columns:
        raise KeyError(f"Mask column '{d['mask_col']}' not in {d['csv']}; set data.mask_col=null to skip masks")
    fold, fold_col = d.get("fold"), d.get("fold_col")
    if fold is not None and fold_col and fold_col in df.columns:
        df[d["split_col"]] = np.where(df[fold_col] == int(fold), "val", "train")
    has_split = d["split_col"] in df.columns
    if not has_split and len(splits) != 1:
        raise ValueError(f"CSV has no '{d['split_col']}' column; request exactly one split name for the whole file")
    loaders, frames = {}, {}
    for split in splits:
        part = (df[df[d["split_col"]] == split] if has_split else df).reset_index(drop=True)
        if part.empty:
            continue
        missing = [p for p in part[d["path_col"]] if not os.path.isfile(_resolve(p, image_dir))]
        if missing:
            raise FileNotFoundError(f"{len(missing)} {split} images missing in {image_dir}, e.g. {missing[:5]}")
        train = split == "train"
        tf = train_transforms(cfg) if train else val_transforms(cfg)
        loaders[split] = make_loader(cfg, part, image_dir, classes, tf, train, data_root)
        frames[split] = part
    return loaders, frames, classes, image_dir
