import numpy as np
import torch

from ..models.factory import class_logits, enable_mc_dropout, seg_logits
from .losses import dice_iou_from_overlap, overlap


def _autocast(device, amp):
    return torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda")


@torch.no_grad()
def predict(model, loader, device, amp=True, criterion=None):
    model.eval()
    probs, targets, indices = [], [], []
    total, n = 0.0, 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"]
        with _autocast(device, amp):
            logits = class_logits(model(x))
        logits = logits.float()
        if criterion is not None:
            total += criterion(logits, y.to(device, non_blocking=True)).item() * x.size(0)
            n += x.size(0)
        probs.append(torch.softmax(logits, dim=1).cpu())
        targets.append(y)
        indices.append(batch["index"])
    loss = total / n if n else None
    return torch.cat(probs).numpy(), torch.cat(targets).numpy(), torch.cat(indices).numpy(), loss


@torch.no_grad()
def predict_segmentation(model, loader, device, amp=True, threshold=0.5):
    model.eval()
    inters, totals, indices = [], [], []
    for batch in loader:
        if "mask" not in batch:
            return None
        x = batch["image"].to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = seg_logits(model(x))
        if logits is None:
            return None
        inter, total = overlap(torch.sigmoid(logits.float()).cpu(), batch["mask"], threshold)
        inters.append(inter)
        totals.append(total)
        indices.append(batch["index"])
    inter, total = torch.cat(inters), torch.cat(totals)
    dice, iou = dice_iou_from_overlap(inter, total)
    dice_global, iou_global = dice_iou_from_overlap(inter.sum(), total.sum())
    idx = torch.cat(indices).numpy()
    order = np.argsort(idx)
    return {"index": idx[order], "dice": dice.numpy()[order], "iou": iou.numpy()[order],
            "dice_global": float(dice_global), "iou_global": float(iou_global)}


@torch.no_grad()
def predict_mc_dropout(model, loader, device, n_passes=20, amp=True):
    n_dropout = enable_mc_dropout(model)
    means, uncs, targets, indices = [], [], [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        passes = []
        for _ in range(n_passes):
            with _autocast(device, amp):
                logits = class_logits(model(x))
            passes.append(torch.softmax(logits.float(), dim=1))
        passes = torch.stack(passes)
        means.append(passes.mean(0).cpu())
        uncs.append(passes.var(0).sum(1).cpu())
        targets.append(batch["label"])
        indices.append(batch["index"])
    model.eval()
    return (torch.cat(means).numpy(), torch.cat(uncs).numpy(), torch.cat(targets).numpy(),
            torch.cat(indices).numpy(), n_dropout)


def predict_tta(model, loaders, device, amp=True):
    runs = [predict(model, loader, device, amp) for loader in loaders]
    order = np.argsort(runs[0][2])
    stacked = np.stack([r[0][np.argsort(r[2])] for r in runs])
    return stacked.mean(0), runs[0][1][order], runs[0][2][order]
