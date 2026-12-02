import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, roc_curve)


def _safe(fn, *args, **kwargs):
    try:
        return float(fn(*args, **kwargs))
    except ValueError:
        return float("nan")


def threshold_metrics(y, score, threshold):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "npv": float(tn / (tn + fn)) if tn + fn else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def youden_threshold(y, score):
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, score)
    thr = np.clip(thr, 0.0, 1.0)
    return float(thr[np.argmax(tpr - fpr)])


def bootstrap_ci(y, score, threshold, n_boot=1000, seed=42, alpha=0.05):
    rng = np.random.default_rng(seed)
    keys = ["auc", "ap", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "npv", "f1"]
    samples = {k: [] for k in keys}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yb, sb = y[i], score[i]
        if len(np.unique(yb)) < 2:
            continue
        m = threshold_metrics(yb, sb, threshold)
        m["auc"] = roc_auc_score(yb, sb)
        m["ap"] = average_precision_score(yb, sb)
        for k in keys:
            samples[k].append(m[k])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))] if v else [float("nan")] * 2
            for k, v in samples.items()}


def binary_report(targets, probs, classes, positive_class, threshold=0.5, n_boot=1000):
    pos = classes.index(positive_class) if positive_class in classes else 1
    neg = 1 - pos
    y = (targets == pos).astype(int)
    score = probs[:, pos]
    pred = (score >= threshold).astype(int)
    m = threshold_metrics(y, score, threshold)
    pred_idx = np.where(pred == 1, pos, neg)
    labels = list(range(len(classes)))
    recall = recall_score(targets, pred_idx, labels=labels, average=None, zero_division=0)
    precision = precision_score(targets, pred_idx, labels=labels, average=None, zero_division=0)
    f1 = f1_score(targets, pred_idx, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(targets, pred_idx, labels=labels)
    return {
        "n": int(len(y)),
        "n_per_class": {c: int((targets == j).sum()) for j, c in enumerate(classes)},
        "positive_class": classes[pos],
        "threshold": float(threshold),
        "accuracy": m["accuracy"],
        "balanced_accuracy": m["balanced_accuracy"],
        "sensitivity": m["sensitivity"],
        "specificity": m["specificity"],
        "precision": m["precision"],
        "npv": m["npv"],
        "f1": m["f1"],
        "f1_macro": float(f1_score(targets, pred_idx, average="macro", zero_division=0)),
        "mcc": _safe(matthews_corrcoef, y, pred),
        "cohen_kappa": _safe(cohen_kappa_score, y, pred),
        "auc": _safe(roc_auc_score, y, score),
        "ap": _safe(average_precision_score, y, score),
        "brier": float(brier_score_loss(y, score)),
        "per_class_recall": {c: float(recall[j]) for j, c in enumerate(classes)},
        "per_class_precision": {c: float(precision[j]) for j, c in enumerate(classes)},
        "per_class_f1": {c: float(f1[j]) for j, c in enumerate(classes)},
        "confusion_matrix": {"rows_true_cols_pred": list(classes), "matrix": cm.tolist()},
        "tp": m["tp"], "tn": m["tn"], "fp": m["fp"], "fn": m["fn"],
        "ci_95": bootstrap_ci(y, score, threshold, n_boot),
    }


ROWS = [
    ("auc", "AUC"), ("ap", "Average precision"), ("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"),
    ("sensitivity", "Sensitivity (recall)"), ("specificity", "Specificity"), ("precision", "Precision (PPV)"),
    ("npv", "NPV"), ("f1", "F1"), ("f1_macro", "F1 macro"), ("mcc", "MCC"), ("cohen_kappa", "Cohen kappa"),
    ("brier", "Brier score"),
]


def _num(v):
    return f"{v:.4f}" if isinstance(v, (int, float)) and v == v else "n/a"


def format_report(title, report):
    ci = report.get("ci_95", {})
    lines = ["", "=" * 64, f" {title}", "=" * 64]
    lines.append(f" n={report['n']}  " + "  ".join(f"{k}={v}" for k, v in report["n_per_class"].items())
                 + f"  positive={report['positive_class']}  threshold={report['threshold']:.2f}")
    lines.append("-" * 64)
    for key, label in ROWS:
        if key not in report:
            continue
        c = ci.get(key)
        band = f"  [{_num(c[0])}, {_num(c[1])}]" if c else ""
        lines.append(f" {label:<22}{_num(report[key])}{band}")
    lines.append("-" * 64)
    lines.append(" Per class        recall     precision  f1")
    for c in report["per_class_recall"]:
        lines.append(f" {c:<16} {_num(report['per_class_recall'][c]):<10} "
                     f"{_num(report['per_class_precision'][c]):<10} {_num(report['per_class_f1'][c])}")
    lines.append("-" * 64)
    lines.append(f" Confusion        TP={report['tp']}  FN={report['fn']}  FP={report['fp']}  TN={report['tn']}")
    y = report.get("val_youden")
    if y:
        lines.append(f" Youden (val thr={y['threshold']:.3f})  acc={_num(y['accuracy'])}  sens={_num(y['sensitivity'])}"
                     f"  spec={_num(y['specificity'])}  f1={_num(y['f1'])}")
    mc = report.get("mc_dropout")
    if mc:
        u = mc["uncertainty"]
        lines.append(f" MC Dropout (N={mc['n_passes']})  auc={_num(mc['auc'])}  acc={_num(mc['accuracy'])}"
                     f"  sens={_num(mc['sensitivity'])}  spec={_num(mc['specificity'])}")
        lines.append(f"   uncertainty mean={u['mean']:.5f}  spearman r={_num(u['spearman_r_error'])}"
                     f" (p={_num(u['spearman_p_error'])})  error AUC={_num(u['error_detection_auc'])}")
        for k, shift in mc.items():
            if k.startswith("uncertainty_shift_val_vs_") and shift:
                other = k.replace("uncertainty_shift_val_vs_", "")
                lines.append(f"   val vs {other} uncertainty  {shift['mean_a']:.5f} vs {shift['mean_b']:.5f}"
                             f"  Mann-Whitney p={_num(shift['mannwhitney_p'])}")
    tta = report.get("tta")
    if tta:
        lines.append(f" TTA  auc={_num(tta['auc'])}  acc={_num(tta['accuracy'])}  sens={_num(tta['sensitivity'])}"
                     f"  spec={_num(tta['specificity'])}  f1={_num(tta['f1'])}")
    seg = report.get("segmentation")
    if seg:
        lines.append(f" Segmentation  dice={seg['dice_mean']:.4f} ± {seg['dice_std']:.4f}"
                     f"  iou={seg['iou_mean']:.4f} ± {seg['iou_std']:.4f}"
                     f"  global dice={seg['dice_global']:.4f}  global iou={seg['iou_global']:.4f}")
    eff = report.get("efficiency")
    if eff:
        lines.append(f" Efficiency  params={eff['params_M']:.2f}M  size={eff['size_MB']:.1f}MB  "
                     + "  ".join(f"{k}={v:.2f}" for k, v in eff.items() if k.startswith("latency")))
    lines.append("=" * 64)
    return "\n".join(lines)
