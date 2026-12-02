import argparse
import glob
import json
import os
import re
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

KEY_METRICS = [
    "auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "npv", "f1", "mcc",
    "ap", "brier", "mc_dropout.auc", "mc_dropout.uncertainty.spearman_r_error",
    "mc_dropout.uncertainty.error_detection_auc", "tta.auc", "segmentation.dice_mean", "segmentation.iou_mean",
    "segmentation.dice_global", "segmentation.iou_global",
]
LOWER_IS_BETTER = {"brier"}
SKIP = {"ci_95", "confusion_matrix", "train_config", "input_size"}


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if k in SKIP:
            continue
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def load(exp_root, splits, runs):
    rows = []
    for path in sorted(glob.glob(os.path.join(exp_root, f"{runs}_*", "results", "*", "*_metrics.json"))):
        m = re.search(rf"{runs}_(\d+)", path)
        with open(path) as f:
            rep = json.load(f)
        if rep.get("split") not in splits:
            continue
        for metric, value in flatten(rep).items():
            if metric == "seed":
                continue
            rows.append({"run": int(m.group(1)), "model": rep["model"], "split": rep["split"],
                         "metric": metric, "value": value})
    return pd.DataFrame(rows)


def t_ci(values, level=0.95):
    n = len(values)
    if n < 2:
        return np.nan, np.nan
    half = stats.t.ppf((1 + level) / 2, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return values.mean() - half, values.mean() + half


def summarise(df):
    rows = []
    for (model, split, metric), g in df.groupby(["model", "split", "metric"]):
        g = g.sort_values("run")
        v = g["value"].to_numpy()
        lo, hi = t_ci(v)
        rows.append({"model": model, "split": split, "metric": metric, "n_runs": len(v),
                     "mean": v.mean(), "std": v.std(ddof=1) if len(v) > 1 else np.nan,
                     "sem": v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan,
                     "ci95_low": lo, "ci95_high": hi, "min": v.min(), "max": v.max(),
                     "runs": " ".join(str(s) for s in g["run"]),
                     "values": " ".join(f"{x:.4f}" for x in v)})
    return pd.DataFrame(rows)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]).clip(max=1.0)
    tmp = np.empty(m)
    tmp[idx] = adj
    out[ok] = tmp
    return out


def compare(df, metrics):
    pair_rows, friedman_rows = [], []
    for split in sorted(df["split"].unique()):
        for metric in metrics:
            sub = df[(df["split"] == split) & (df["metric"] == metric)]
            if sub.empty:
                continue
            wide = sub.pivot_table(index="run", columns="model", values="value")
            block = []
            for a, b in combinations(sorted(wide.columns), 2):
                pair = wide[[a, b]].dropna()
                n = len(pair)
                d = (pair[a] - pair[b]).to_numpy()
                row = {"split": split, "metric": metric, "model_a": a, "model_b": b, "n_runs": n,
                       "mean_a": pair[a].mean(), "mean_b": pair[b].mean(), "mean_diff": d.mean() if n else np.nan,
                       "t_stat": np.nan, "t_p": np.nan, "wilcoxon_p": np.nan, "cohen_dz": np.nan}
                if n >= 2 and np.std(d, ddof=1) > 0:
                    t = stats.ttest_rel(pair[a], pair[b])
                    row["t_stat"], row["t_p"] = t.statistic, t.pvalue
                    row["cohen_dz"] = d.mean() / d.std(ddof=1)
                if n >= 2 and np.any(d != 0):
                    row["wilcoxon_p"] = stats.wilcoxon(d, zero_method="zsplit").pvalue
                better = row["mean_a"] < row["mean_b"] if metric in LOWER_IS_BETTER else row["mean_a"] > row["mean_b"]
                row["better"] = a if better else b
                block.append(row)
            if block:
                adj = holm([r["t_p"] for r in block])
                for r, p in zip(block, adj):
                    r["t_p_holm"] = p
                    r["significant_0.05"] = bool(p < 0.05) if np.isfinite(p) else False
                pair_rows += block
            complete = wide.dropna()
            tied = complete.to_numpy()
            if complete.shape[1] >= 3 and complete.shape[0] >= 2 and not np.all(tied == tied[:, :1]):
                f = stats.friedmanchisquare(*[complete[c] for c in complete.columns])
                ranks = complete.rank(axis=1, ascending=metric in LOWER_IS_BETTER).mean()
                friedman_rows.append({"split": split, "metric": metric, "n_models": complete.shape[1],
                                      "n_runs": complete.shape[0], "chi2": f.statistic, "p": f.pvalue,
                                      "mean_ranks": "; ".join(f"{k}={v:.2f}" for k, v in ranks.sort_values().items())})
    return pd.DataFrame(pair_rows), pd.DataFrame(friedman_rows)


def paper_table(summary, split, metrics):
    s = summary[(summary["split"] == split) & (summary["metric"].isin(metrics))]
    s = s.assign(cell=s.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}" if np.isfinite(r["std"])
                              else f"{r['mean']:.4f}", axis=1))
    t = s.pivot(index="model", columns="metric", values="cell")
    return t[[m for m in metrics if m in t.columns]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_root", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--runs", choices=["seed", "fold"], default="seed")
    ap.add_argument("--expected", nargs="+", type=int, default=None)
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.exp_root, "aggregate")
    os.makedirs(out_dir, exist_ok=True)
    df = load(args.exp_root, set(args.splits), args.runs)
    if df.empty:
        raise SystemExit(f"No metrics found under {args.exp_root}/{args.runs}_*/results")

    found = df.groupby("model")["run"].apply(lambda s: sorted(set(s)))
    for model, runs in found.items():
        missing = sorted(set(args.expected or []) - set(runs))
        print(f"{model}: {args.runs}s {runs}" + (f" | missing {missing}" if missing else ""))

    df.to_csv(os.path.join(out_dir, "per_run_long.csv"), index=False)
    summary = summarise(df)
    summary.to_csv(os.path.join(out_dir, "run_summary.csv"), index=False)
    metrics = [m for m in KEY_METRICS if m in set(df["metric"])]
    for split in args.splits:
        if split in set(df["split"]):
            paper_table(summary, split, metrics).to_csv(os.path.join(out_dir, f"table_{split}_mean_std.csv"))
    pairs, friedman = compare(df, metrics)
    pairs.to_csv(os.path.join(out_dir, "pairwise_tests.csv"), index=False)
    friedman.to_csv(os.path.join(out_dir, "friedman_tests.csv"), index=False)

    split = "test" if "test" in set(df["split"]) else sorted(set(df["split"]))[0]
    print(f"\n{split} AUC (mean ± std across {args.runs}s):")
    t = summary[(summary["split"] == split) & (summary["metric"] == "auc")].sort_values("mean", ascending=False)
    for _, r in t.iterrows():
        print(f"  {r['model']:<26} {r['mean']:.4f} ± {r['std']:.4f}  "
              f"95% CI [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]  n={r['n_runs']}")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
