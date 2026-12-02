import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch

from core.data.dataset import build_loaders, make_loader
from core.data.transforms import tta_transforms
from core.engine.evaluator import predict, predict_mc_dropout, predict_segmentation, predict_tta
from core.models.factory import build_model
from core.utils.checkpoint import load_checkpoint
from core.utils.config import apply_overrides
from core.utils.efficiency import count_params, measure_latency, model_size_mb
from core.utils.logger import get_logger
from core.utils.plots import plot_confusion, plot_history, plot_pr, plot_roc, plot_uncertainty
from core.utils.report import binary_report, format_report, threshold_metrics, youden_threshold
from core.utils.uncertainty import uncertainty_report, uncertainty_shift


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--opts", nargs="*", default=[])
    return ap.parse_args()


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def efficiency(model, cfg, device):
    runs = cfg["eval"]["latency_runs"]
    img = cfg["model"]["img_size"]
    out = {"params_M": count_params(model), "size_MB": model_size_mb(model), "input_size": [3, img, img]}
    out[f"latency_ms_{device.type}_bs1"] = measure_latency(model, img, device, runs)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        ms = measure_latency(model, img, device, max(10, runs // 2), batch_size=32)
        out["throughput_img_per_s_cuda_bs32"] = 32 / (ms / 1000)
        out["peak_gpu_memory_MB_bs32"] = torch.cuda.max_memory_allocated() / 1024 ** 2
        out["latency_ms_cpu_bs1"] = measure_latency(model.to("cpu"), img, torch.device("cpu"), max(10, runs // 5))
        model.to(device)
    model.eval()
    return out


def main():
    args = parse_args()
    state = load_checkpoint(args.checkpoint)
    cfg = apply_overrides(state["config"], args.opts)
    classes = state["classes"]
    name = cfg["model"]["name"]
    exp_path = os.path.normpath(args.exp_dir)
    exp_name = os.path.basename(exp_path)
    if exp_name.startswith(("seed_", "fold_")):
        exp_name = os.path.basename(os.path.dirname(exp_path))
    seed = int(cfg.get("seed", -1))
    positive = cfg["data"].get("positive_class") or classes[-1]
    pos, neg = classes.index(positive), classes[1 - classes.index(positive)]
    thr = cfg["eval"]["threshold"]

    results_dir = os.path.join(args.exp_dir, "results", name)
    fig_dir = os.path.join(results_dir, "figures")
    log_dir = os.path.join(args.exp_dir, "logs", name)
    for d in (results_dir, fig_dir, log_dir):
        os.makedirs(d, exist_ok=True)
    logger = get_logger(f"eval_{name}", os.path.join(log_dir, f"eval_{name}.log"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, len(classes), pretrained=False)
    model.load_state_dict(state["model"])
    model.to(device).eval()

    history = state.get("history", [])
    monitor = state.get("monitor", "auroc_macro")
    best_epoch = int(state["epoch"])
    if history:
        scores = [h.get(f"val_{monitor}", np.nan) for h in history]
        best_epoch = int(history[int(np.nanargmax(scores))]["epoch"])
        plot_history(history, monitor, os.path.join(fig_dir, f"{name}_training_curves.png"), name)
    logger.info(f"Loaded {args.checkpoint} (best epoch {best_epoch})")

    loaders, frames, _, image_dir = build_loaders(cfg, args.data_root, tuple(args.splits), classes=classes)
    n_passes = cfg["eval"]["mc_passes"]
    out = {}
    for split in args.splits:
        if split not in loaders:
            logger.info(f"Split '{split}' not found in CSV, skipped")
            continue
        probs, targets, idx, _ = predict(model, loaders[split], device, cfg["train"]["amp"])
        mc_mean, mc_unc, mc_t, mc_idx, n_drop = predict_mc_dropout(model, loaders[split], device, n_passes,
                                                                   cfg["train"]["amp"])
        order = np.argsort(idx)
        mc_order = np.argsort(mc_idx)
        rec = {"probs": probs[order], "targets": targets[order], "idx": idx[order],
               "mc_mean": mc_mean[mc_order], "mc_unc": mc_unc[mc_order], "n_dropout": n_drop}
        if args.tta:
            tta_loaders = [make_loader(cfg, frames[split], image_dir, classes, tf, False, args.data_root)
                           for tf in tta_transforms(cfg)]
            rec["tta"] = predict_tta(model, tta_loaders, device, cfg["train"]["amp"])[0]
        if cfg["model"].get("segmentation"):
            rec["seg"] = predict_segmentation(model, loaders[split], device, cfg["train"]["amp"])
        out[split] = rec
        logger.info(f"[{split}] predicted n={len(targets)} (MC passes={n_passes}, dropout layers={n_drop})")

    tuned, val_unc = None, None
    if "val" in out:
        tuned = youden_threshold((out["val"]["targets"] == pos).astype(int), out["val"]["probs"][:, pos])
        val_unc = out["val"]["mc_unc"]
        logger.info(f"Youden threshold from val: {tuned:.4f}")
    else:
        val_json = os.path.join(results_dir, f"{name}_val_metrics.json")
        val_csv = os.path.join(results_dir, f"{name}_val_predictions.csv")
        if os.path.isfile(val_json):
            with open(val_json) as f:
                tuned = (json.load(f).get("val_youden") or {}).get("threshold")
            if tuned is not None:
                logger.info(f"Youden threshold from saved val results: {tuned:.4f}")
        if os.path.isfile(val_csv):
            saved = pd.read_csv(val_csv)
            if "mc_uncertainty" in saved:
                val_unc = saved["mc_uncertainty"].to_numpy()

    eff = efficiency(model, cfg, device)
    logger.info(f"Efficiency: {json.dumps(clean(eff))}")

    rows = []
    for split, r in out.items():
        probs, targets = r["probs"], r["targets"]
        y = (targets == pos).astype(int)
        score = probs[:, pos]
        report = {
            "exp_name": exp_name, "seed": seed, "model": name, "augment": cfg["augment"]["mode"], "split": split,
            "best_epoch": best_epoch, "best_model": os.path.abspath(args.checkpoint), "monitor": f"val_{monitor}",
            **binary_report(targets, probs, classes, positive, thr, args.n_boot),
        }
        if tuned is not None:
            report["val_youden"] = threshold_metrics(y, score, tuned)

        mc_score = r["mc_mean"][:, pos]
        mc_pred = (mc_score >= thr).astype(int)
        report["mc_dropout"] = {
            "n_passes": n_passes, "dropout_layers": r["n_dropout"],
            **{k: v for k, v in binary_report(targets, r["mc_mean"], classes, positive, thr, 0).items()
               if k not in ("ci_95", "n", "n_per_class", "positive_class")},
            "uncertainty": uncertainty_report(y, mc_pred, r["mc_unc"]),
        }
        if val_unc is not None and split != "val":
            report["mc_dropout"][f"uncertainty_shift_val_vs_{split}"] = uncertainty_shift(val_unc, r["mc_unc"])
        if "tta" in r:
            report["tta"] = {k: v for k, v in binary_report(targets, r["tta"], classes, positive, thr, 0).items()
                             if k not in ("ci_95", "n", "n_per_class", "positive_class")}
        if r.get("seg") is not None:
            report["segmentation"] = {"dice_mean": r["seg"]["dice"].mean(), "dice_std": r["seg"]["dice"].std(),
                                      "iou_mean": r["seg"]["iou"].mean(), "iou_std": r["seg"]["iou"].std(),
                                      "dice_global": r["seg"]["dice_global"], "iou_global": r["seg"]["iou_global"]}
        report["efficiency"] = eff
        report["train_config"] = {k: cfg["train"][k] for k in ("epochs", "batch_size", "lr", "min_lr",
                                                                "weight_decay", "patience", "class_weighting")}
        out[split]["report"] = report

        part = frames[split].iloc[r["idx"]].reset_index(drop=True)
        pred = pd.DataFrame({cfg["data"]["path_col"]: part[cfg["data"]["path_col"]],
                             "true": [classes[t] for t in targets]})
        for j, c in enumerate(classes):
            pred[f"prob_{c}"] = probs[:, j]
        pred["pred"] = np.where(score >= thr, positive, neg)
        if tuned is not None:
            pred["pred_youden"] = np.where(score >= tuned, positive, neg)
        pred[f"mc_prob_{positive}"] = mc_score
        pred["mc_pred"] = np.where(mc_pred == 1, positive, neg)
        pred["mc_uncertainty"] = r["mc_unc"]
        if "tta" in r:
            pred[f"tta_prob_{positive}"] = r["tta"][:, pos]
        if r.get("seg") is not None:
            pred["dice"], pred["iou"] = r["seg"]["dice"], r["seg"]["iou"]
        pred["correct"] = pred["pred"] == pred["true"]
        tag = f"{name}_{split}"
        pred.to_csv(os.path.join(results_dir, f"{tag}_predictions.csv"), index=False)
        pd.DataFrame({"filename": pred[cfg["data"]["path_col"]], "true_label": pred["true"],
                      "predicted_label": pred["pred"], f"probability_{positive}": score}).to_csv(
            os.path.join(results_dir, f"{name}_seed{seed}_{split}_shared.csv"), index=False)

        title = f"{name} ({split}, n={len(y)})"
        if len(np.unique(y)) > 1:
            plot_roc(y, score, report["auc"], os.path.join(fig_dir, f"{tag}_roc.png"), title)
            plot_pr(y, score, report["ap"], os.path.join(fig_dir, f"{tag}_pr.png"), title)
        plot_confusion(report["confusion_matrix"]["matrix"], classes,
                       os.path.join(fig_dir, f"{tag}_confusion.png"), title)
        plot_uncertainty(r["mc_unc"], mc_pred == y, os.path.join(fig_dir, f"{tag}_uncertainty.png"), title)

        u = report["mc_dropout"]["uncertainty"]
        logger.info(format_report(f"{name} | {split.upper()} | seed {seed}", clean(report)))
        ci = report["ci_95"]
        logger.info(f"[{split}] acc={report['accuracy']:.4f} bacc={report['balanced_accuracy']:.4f} "
                    f"sens={report['sensitivity']:.4f} spec={report['specificity']:.4f} auc={report['auc']:.4f} "
                    f"[{ci['auc'][0]:.4f}, {ci['auc'][1]:.4f}] | mc_auc={report['mc_dropout']['auc']:.4f} "
                    f"unc_r={u['spearman_r_error']}")
        rows.append({"exp_name": exp_name, "seed": seed, "model": name, "augment": cfg["augment"]["mode"], "split": split,
                     "n": report["n"], "best_epoch": best_epoch,
                     **{k: report[k] for k in ("accuracy", "balanced_accuracy", "sensitivity", "specificity",
                                               "precision", "npv", "f1", "mcc", "auc", "ap", "brier")},
                     "auc_ci_low": ci["auc"][0], "auc_ci_high": ci["auc"][1],
                     "mc_auc": report["mc_dropout"]["auc"], "mc_accuracy": report["mc_dropout"]["accuracy"],
                     "unc_mean": u["mean"], "unc_spearman_r": u["spearman_r_error"],
                     "unc_spearman_p": u["spearman_p_error"],
                     "tta_auc": report["tta"]["auc"] if "tta" in report else None,
                     "dice": report["segmentation"]["dice_mean"] if "segmentation" in report else None,
                     "iou": report["segmentation"]["iou_mean"] if "segmentation" in report else None,
                     "dice_global": report["segmentation"]["dice_global"] if "segmentation" in report else None,
                     "params_M": eff["params_M"], "size_MB": eff["size_MB"]})

    for split, r in out.items():
        with open(os.path.join(results_dir, f"{name}_{split}_metrics.json"), "w") as f:
            json.dump(clean(r["report"]), f, indent=2)
    tag = "_".join(args.splits)
    pd.DataFrame(rows).to_csv(os.path.join(results_dir, f"{name}_summary_{tag}.csv"), index=False)


if __name__ == "__main__":
    main()
