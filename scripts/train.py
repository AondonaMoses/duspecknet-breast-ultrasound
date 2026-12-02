import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from core.data.dataset import build_loaders
from core.engine.losses import build_criterion
from core.engine.trainer import Trainer
from core.models.factory import build_model
from core.utils.checkpoint import latest_checkpoint
from core.utils.config import load_config, save_config
from core.utils.efficiency import count_params
from core.utils.logger import get_logger
from core.utils.seed import seed_everything


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--weights_dir", default=None)
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--opts", nargs="*", default=[])
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.opts)
    seed_everything(cfg["seed"])
    name = cfg["model"]["name"]

    ckpt_dir = os.path.join(args.exp_dir, "checkpoints", name)
    results_dir = os.path.join(args.exp_dir, "results", name)
    log_dir = os.path.join(args.exp_dir, "logs", name)
    for d in (ckpt_dir, results_dir, log_dir):
        os.makedirs(d, exist_ok=True)

    logger = get_logger(f"train_{name}", os.path.join(log_dir, f"train_{name}.log"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Model: {name} | Augment: {cfg['augment']['mode']} | Segmentation: "
                f"{bool(cfg['model'].get('segmentation'))} | Fold: {cfg['data'].get('fold')} | Device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    if cfg["model"].get("segmentation") and not cfg["data"].get("mask_col"):
        raise ValueError("model.segmentation is true but data.mask_col is not set")
    loaders, frames, classes, _ = build_loaders(cfg, args.data_root, ("train", "val"))
    logger.info(f"Classes: {classes} | Train: {len(frames['train'])} | Val: {len(frames['val'])}")
    save_config(cfg, os.path.join(results_dir, f"{name}_config.yaml"))

    model = build_model(cfg, len(classes), args.weights_dir).to(device)
    logger.info(f"Parameters: {count_params(model):.3f}M")
    criterion = build_criterion(cfg, loaders["train"].dataset.targets, len(classes), device)

    trainer = Trainer(cfg, model, loaders, criterion, classes, device, ckpt_dir, results_dir, logger)
    if args.resume == "auto":
        path = latest_checkpoint(ckpt_dir)
        if path:
            trainer.resume(path)
    elif args.resume != "none":
        trainer.resume(args.resume)
    trainer.fit()


if __name__ == "__main__":
    main()
