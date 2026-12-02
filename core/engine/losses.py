import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_criterion(cfg, targets, num_classes, device):
    t = cfg["train"]
    weight = None
    if t["class_weighting"]:
        counts = np.maximum(np.bincount(targets, minlength=num_classes), 1).astype(np.float64)
        weight = torch.tensor(counts.sum() / (num_classes * counts), dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=t["label_smoothing"])


def dice_loss(logits, target, smooth=1.0):
    pred = torch.sigmoid(logits).contiguous().view(-1)
    target = target.contiguous().view(-1)
    inter = (pred * target).sum()
    return 1 - (2.0 * inter + smooth) / (pred.sum() + target.sum() + smooth)


def segmentation_loss(logits, target):
    logits = logits.float()
    return 0.5 * dice_loss(logits, target) + 0.5 * F.binary_cross_entropy_with_logits(logits, target)


def overlap(prob, target, threshold=0.5):
    pred = (prob > threshold).float().flatten(1)
    target = target.flatten(1)
    return (pred * target).sum(1), pred.sum(1) + target.sum(1)


def dice_iou_from_overlap(inter, total, smooth=1.0):
    dice = (2 * inter + smooth) / (total + smooth)
    iou = (inter + smooth) / (total - inter + smooth)
    return dice, iou
