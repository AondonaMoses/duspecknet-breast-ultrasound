import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score


def _f(x):
    return float(x) if np.isfinite(x) else float("nan")


def uncertainty_report(y, pred, unc, coverages=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    err = (pred != y).astype(int)
    out = {
        "mean": _f(unc.mean()), "std": _f(unc.std()), "median": _f(np.median(unc)),
        "mean_correct": _f(unc[err == 0].mean()) if (err == 0).any() else float("nan"),
        "mean_incorrect": _f(unc[err == 1].mean()) if (err == 1).any() else float("nan"),
    }
    if err.min() != err.max() and unc.min() != unc.max():
        r, p = spearmanr(unc, err)
        out["spearman_r_error"], out["spearman_p_error"] = _f(r), _f(p)
        u = mannwhitneyu(unc[err == 1], unc[err == 0], alternative="greater")
        out["mannwhitney_incorrect_gt_correct_p"] = _f(u.pvalue)
        out["error_detection_auc"] = _f(roc_auc_score(err, unc))
    else:
        out.update({"spearman_r_error": float("nan"), "spearman_p_error": float("nan"),
                    "mannwhitney_incorrect_gt_correct_p": float("nan"), "error_detection_auc": float("nan")})
    order = np.argsort(unc, kind="stable")
    retained = {}
    for c in coverages:
        k = max(1, int(round(c * len(y))))
        keep = order[:k]
        retained[f"{int(c * 100)}%"] = {"n": int(k), "accuracy": _f((pred[keep] == y[keep]).mean())}
    out["accuracy_vs_coverage"] = retained
    return out


def uncertainty_shift(unc_a, unc_b):
    if len(unc_a) == 0 or len(unc_b) == 0:
        return {}
    u = mannwhitneyu(unc_b, unc_a, alternative="two-sided")
    return {"mean_a": _f(unc_a.mean()), "mean_b": _f(unc_b.mean()), "mannwhitney_p": _f(u.pvalue)}
