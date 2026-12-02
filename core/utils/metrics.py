import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


def compute_metrics(probs, targets, task, classes, threshold=0.5, positive_class=None):
    summary, per_class = {}, {}
    if task == "multilabel":
        preds = (probs >= threshold).astype(int)
        aucs, aps = [], []
        for j, c in enumerate(classes):
            row = {"f1": float(f1_score(targets[:, j], preds[:, j], zero_division=0))}
            if len(np.unique(targets[:, j])) > 1:
                row["auroc"] = float(roc_auc_score(targets[:, j], probs[:, j]))
                row["ap"] = float(average_precision_score(targets[:, j], probs[:, j]))
                aucs.append(row["auroc"])
                aps.append(row["ap"])
            else:
                row["auroc"], row["ap"] = float("nan"), float("nan")
            per_class[c] = row
        summary["auroc_macro"] = float(np.mean(aucs)) if aucs else float("nan")
        summary["map"] = float(np.mean(aps)) if aps else float("nan")
        summary["f1_macro"] = float(f1_score(targets, preds, average="macro", zero_division=0))
        summary["f1_micro"] = float(f1_score(targets, preds, average="micro", zero_division=0))
    elif len(classes) == 2:
        pos = classes.index(positive_class) if positive_class in classes else 1
        score = probs[:, pos]
        y = (targets == pos).astype(int)
        preds = (score >= threshold).astype(int)
        tp = int(((preds == 1) & (y == 1)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        sens = tp / (tp + fn) if tp + fn else float("nan")
        spec = tn / (tn + fp) if tn + fp else float("nan")
        summary["auroc_macro"] = float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else float("nan")
        summary["ap"] = float(average_precision_score(y, score)) if len(np.unique(y)) > 1 else float("nan")
        summary["acc"] = float(accuracy_score(y, preds))
        summary["balanced_acc"] = float(np.nanmean([sens, spec]))
        summary["sensitivity"] = float(sens)
        summary["specificity"] = float(spec)
        summary["ppv"] = float(tp / (tp + fp)) if tp + fp else float("nan")
        summary["npv"] = float(tn / (tn + fn)) if tn + fn else float("nan")
        summary["f1"] = float(f1_score(y, preds, zero_division=0))
        summary["f1_macro"] = float(f1_score(y, preds, average="macro", zero_division=0))
        summary.update({"tp": tp, "tn": tn, "fp": fp, "fn": fn})
        per_class = {str(c): {"support": int((targets == j).sum())} for j, c in enumerate(classes)}
    else:
        preds = probs.argmax(1)
        summary["acc"] = float(accuracy_score(targets, preds))
        summary["f1_macro"] = float(f1_score(targets, preds, average="macro", zero_division=0))
        try:
            if probs.shape[1] == 2:
                summary["auroc_macro"] = float(roc_auc_score(targets, probs[:, 1]))
            else:
                summary["auroc_macro"] = float(roc_auc_score(targets, probs, multi_class="ovr", average="macro",
                                                             labels=list(range(len(classes)))))
        except ValueError:
            summary["auroc_macro"] = float("nan")
        f1s = f1_score(targets, preds, average=None, labels=list(range(len(classes))), zero_division=0)
        for j, c in enumerate(classes):
            per_class[str(c)] = {"f1": float(f1s[j]), "support": int((targets == j).sum())}
    return summary, per_class
