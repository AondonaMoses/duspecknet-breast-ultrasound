import json
import math
import os
import time

import pandas as pd
import torch
import torch.nn as nn

from ..models.factory import class_logits, seg_logits
from ..utils.checkpoint import load_checkpoint, save_best, save_checkpoint
from ..utils.metrics import compute_metrics
from .evaluator import predict, predict_segmentation
from .losses import segmentation_loss
from .scheduler import build_scheduler


class Trainer:
    def __init__(self, cfg, model, loaders, criterion, classes, device, ckpt_dir, results_dir, logger):
        self.cfg = cfg
        self.t = cfg["train"]
        self.model = model
        self.loaders = loaders
        self.criterion = criterion
        self.classes = classes
        self.device = device
        self.ckpt_dir = ckpt_dir
        self.logger = logger
        steps = len(loaders["train"])
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=self.t["lr"], weight_decay=self.t["weight_decay"])
        self.scheduler = build_scheduler(self.optimizer, self.t["epochs"] * steps, self.t["warmup_epochs"] * steps,
                                         self.t.get("min_lr", 0.0) / self.t["lr"])
        self.amp = bool(self.t["amp"]) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.segmentation = bool(cfg["model"].get("segmentation")) and bool(cfg["data"].get("mask_col"))
        monitor = self.t["monitor"]
        if monitor == "auto":
            monitor = "dice_global" if self.segmentation else "auroc_macro"
        self.monitor = monitor
        self.start_epoch, self.best, self.bad = 1, -math.inf, 0
        self.finished = False
        self.history = []
        self.history_path = os.path.join(results_dir, f"{cfg['model']['name']}_history.csv")

    def state(self, epoch):
        return {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best": self.best,
            "bad": self.bad,
            "finished": self.finished,
            "monitor": self.monitor,
            "history": self.history,
            "classes": self.classes,
            "config": self.cfg,
        }

    def resume(self, path):
        s = load_checkpoint(path, self.device)
        self.model.load_state_dict(s["model"])
        self.optimizer.load_state_dict(s["optimizer"])
        self.scheduler.load_state_dict(s["scheduler"])
        self.scaler.load_state_dict(s["scaler"])
        self.start_epoch = s["epoch"] + 1
        self.best, self.bad = s["best"], s["bad"]
        self.finished = s.get("finished", False)
        self.history = s.get("history", [])
        self.logger.info(f"Resumed from {path} (epoch {s['epoch']}, best {self.monitor}={self.best:.4f})")

    def _train_one_epoch(self):
        self.model.train()
        total, n = 0.0, 0
        for batch in self.loaders["train"]:
            x = batch["image"].to(self.device, non_blocking=True)
            y = batch["label"].to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                out = self.model(x)
                loss = self.criterion(class_logits(out), y)
                if self.segmentation:
                    mask = batch["mask"].to(self.device, non_blocking=True)
                    loss = self.t["cls_weight"] * loss + self.t["seg_weight"] * segmentation_loss(seg_logits(out), mask)
            self.scaler.scale(loss).backward()
            if self.t["grad_clip"]:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.t["grad_clip"])
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            total += loss.item() * x.size(0)
            n += x.size(0)
        return total / max(n, 1)

    def _log_row(self, row):
        self.history.append(row)
        pd.DataFrame(self.history).to_csv(self.history_path, index=False)
        self.logger.info(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    def _log_best(self, reason):
        key = f"val_{self.monitor}"
        scored = [h for h in self.history if isinstance(h.get(key), (int, float)) and h[key] == h[key]]
        if not scored:
            self.logger.info(f"Training finished ({reason}). No valid {key} recorded.")
            return
        best = max(scored, key=lambda h: h[key])
        last = self.history[-1]
        lines = ["", "=" * 64, f" Training finished ({reason})",
                 f" Best epoch {best['epoch']} of {last['epoch']}  ({key}={best[key]:.4f})", "=" * 64,
                 f" {'Metric':<22}{'Best epoch':<14}{'Last epoch':<14}", "-" * 64]
        for k, v in best.items():
            if k in ("epoch", "lr", "time_s"):
                continue
            label = k.replace("val_", "")
            fmt = (lambda x: f"{x:.4f}" if isinstance(x, float) else str(x))
            lines.append(f" {label:<22}{fmt(v):<14}{fmt(last.get(k, float('nan'))):<14}")
        total = sum(h.get("time_s", 0) for h in self.history)
        lines += ["-" * 64, f" Total training time {total / 60:.1f} min over {len(self.history)} epochs", "=" * 64]
        self.logger.info("\n".join(lines))
        with open(self.history_path.replace("_history.csv", "_best_val.json"), "w") as f:
            json.dump({"best_epoch": best["epoch"], "last_epoch": last["epoch"], "reason": reason,
                       "monitor": key, "best": best, "last": last}, f, indent=2)

    def fit(self):
        if self.finished:
            self._log_best("already finished")
            return
        epochs = self.t["epochs"]
        for epoch in range(self.start_epoch, epochs + 1):
            t0 = time.time()
            lr = self.optimizer.param_groups[0]["lr"]
            train_loss = self._train_one_epoch()
            probs, targets, _, val_loss = predict(self.model, self.loaders["val"], self.device, self.amp,
                                                  self.criterion)
            metrics, _ = compute_metrics(probs, targets, self.cfg["task"], self.classes, self.cfg["eval"]["threshold"],
                                         self.cfg["data"].get("positive_class"))
            if self.segmentation:
                seg = predict_segmentation(self.model, self.loaders["val"], self.device, self.amp)
                metrics["dice"], metrics["iou"] = float(seg["dice"].mean()), float(seg["iou"].mean())
                metrics["dice_global"], metrics["iou_global"] = seg["dice_global"], seg["iou_global"]
            score = metrics.get(self.monitor, float("nan"))
            score = -math.inf if score is None or math.isnan(score) else score
            improved = score > self.best
            if improved:
                self.best, self.bad = score, 0
            else:
                self.bad += 1
            stop = self.bad >= self.t["patience"] or epoch == epochs
            self.finished = stop
            self._log_row({"epoch": epoch, "lr": lr, "train_loss": train_loss, "val_loss": val_loss,
                           **{f"val_{k}": v for k, v in metrics.items()}, "time_s": round(time.time() - t0, 1)})
            state = self.state(epoch)
            if improved:
                save_best(state, self.ckpt_dir)
                self.logger.info(f"New best {self.monitor}={self.best:.4f} at epoch {epoch}")
            if stop or epoch % self.t["save_every"] == 0:
                save_checkpoint(state, self.ckpt_dir, epoch, self.t["keep_last"])
            if stop:
                self._log_best("early stopping" if epoch < epochs else "max epochs reached")
                break
