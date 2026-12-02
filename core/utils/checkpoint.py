import glob
import os
import re

import torch

_PATTERN = re.compile(r"checkpoint_epoch_(\d+)\.pth$")


def list_checkpoints(ckpt_dir):
    items = []
    for p in glob.glob(os.path.join(ckpt_dir, "checkpoint_epoch_*.pth")):
        m = _PATTERN.search(os.path.basename(p))
        if m:
            items.append((int(m.group(1)), p))
    return [p for _, p in sorted(items)]


def latest_checkpoint(ckpt_dir):
    ckpts = list_checkpoints(ckpt_dir)
    if ckpts:
        return ckpts[-1]
    best = os.path.join(ckpt_dir, "best_model.pth")
    return best if os.path.isfile(best) else None


def _atomic_save(state, path):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def save_checkpoint(state, ckpt_dir, epoch, keep_last=0):
    path = os.path.join(ckpt_dir, f"checkpoint_epoch_{epoch}.pth")
    _atomic_save(state, path)
    if keep_last and keep_last > 0:
        for old in list_checkpoints(ckpt_dir)[:-keep_last]:
            os.remove(old)
    return path


def save_best(state, ckpt_dir):
    path = os.path.join(ckpt_dir, "best_model.pth")
    _atomic_save(state, path)
    return path


def load_checkpoint(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)
