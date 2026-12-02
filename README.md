# DUSpeckNet: Domain-Specific Augmentation and Uncertainty Quantification for Breast Ultrasound

Code for the paper *Domain-Specific Augmentation and Uncertainty Quantification for Robust Breast Ultrasound Lesion Segmentation and Classification* (MICCAI 2026 Workshops and Challenges, MIRASOL).

**[Paper (open access)](https://papers.miccai.org/miccai-2026-sat/paper/MIRASOL_026.pdf)** | **[Supplementary material](https://papers.miccai.org/miccai-2026-sat/supp/MIRASOL_026_supp.pdf)** | SpringerLink DOI: pending

The framework trains a shared encoder with a segmentation decoder and a classification head, combines ultrasound-specific augmentation (US-Aug) with Monte Carlo Dropout uncertainty, and includes DUSpeckNet, a lightweight dual-task network (6.5M parameters) trained from scratch for resource-constrained deployment.

Every model contains the full dual-task architecture, but **segmentation is off by default**: only the encoder and classification head are built and trained (benign vs malignant). Set `model.segmentation=true` to train segmentation and classification jointly, as in the paper (see [Segmentation](#segmentation)).

## Highlights

- **Dual-task framework:** ResNet34, ResNet50 and EfficientNet-B3 encoders with a classification head and an optional U-Net segmentation decoder.
- **US-Aug:** speckle noise, acoustic shadowing and depth-dependent gain variation, modelling real B-mode artefacts.
- **DUSpeckNet:** speckle-aware stem, MBConv encoder, spatial-attention decoder and temperature-scaled head, with 51.8% fewer parameters than EfficientNet-B3 and no pretraining.
- **Uncertainty:** MC Dropout (N=20) with error-detection analysis, accuracy versus coverage and uncertainty shift between cohorts.
- **Evaluation:** bootstrap confidence intervals, validation-tuned Youden threshold, test-time augmentation, efficiency profiling, and statistical comparison across folds or seeds.

## Results (5-fold CV)

| Configuration | Dice | IoU | Acc. | F1 | AUC |
|---|---|---|---|---|---|
| ResNet50 + US-Aug | **0.8814** | **0.7879** | 0.8860 | 0.8207 | 0.9396 |
| EfficientNet-B3 + US-Aug | 0.8774 | 0.7815 | **0.8936** | **0.8365** | **0.9432** |
| DUSpeckNet (6.5M) | 0.8539 | 0.7451 | 0.8615 | 0.7822 | 0.9155 |

On the external ABreast cohort (n=20, all benign), transfer is assessed for segmentation only. Zero-shot Dice: EfficientNet-B3 0.8485, DUSpeckNet 0.8190. Classification uncertainty of the pretrained model tracked error (Spearman r=0.34, p<0.001), while that of the from-scratch model did not (r=0.15, n.s.). Full tables are in the paper.

## Repository structure

```
.
├── configs/
│   ├── base.yaml            shared settings (data, US-Aug, optimiser, early stopping, MC Dropout)
│   └── models/              one file per configuration
├── core/
│   ├── data/                dataset, transforms (baseline, US-Aug, TTA), ultrasound augmentations
│   ├── engine/              trainer, evaluator (standard, MC Dropout, TTA), losses, scheduler
│   ├── models/factory.py    builds the model named in the config
│   └── utils/               metrics, reporting, uncertainty, plots, efficiency, checkpoints
├── encoder_models/          pretrained encoders with U-Net decoder and classification head
├── duspecknet/              DUSpeckNet, trained from scratch
├── scripts/                 make_folds.py, train.py, evaluate.py, aggregate.py
├── slurm/                   job templates for SLURM clusters
└── data/README.md           dataset sources and expected format
```

## Installation

```bash
git clone https://github.com/aondonamoses/duspecknet-breast-ultrasound.git
cd duspecknet-breast-ultrasound
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The paper results were produced with Python 3.12 and PyTorch 2.11 on an NVIDIA Tesla P100 (16 GB).

## Data

Datasets are not included. See [`data/README.md`](data/README.md) for sources, the `manifest.csv` format and fold creation:

```bash
python scripts/make_folds.py --manifest /path/to/combined_dataset/manifest.csv \
    --out /path/to/combined_dataset/manifest_folds.csv
```

## Pretrained weights

ImageNet weights for the encoders are downloaded automatically. To use local copies instead (for example on compute nodes without internet access), download them once and pass `--weights_dir`:

```bash
mkdir -p weights && cd weights
wget https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b3-5fb5a3c3.pth
wget https://download.pytorch.org/models/resnet50-19c8e357.pth
wget https://download.pytorch.org/models/resnet34-333f7ec4.pth
```

DUSpeckNet needs no pretrained weights.

## Training

Train one fold of one configuration (classification only, the default):

```bash
python scripts/train.py --config configs/models/efficientnet_b3_usaug.yaml \
    --data_root /path/to/combined_dataset --exp_dir experiments/fold_0 --opts data.fold=0
```

Any config value can be overridden with `--opts key=value`. Training resumes from the latest checkpoint when rerun.

| Option | Effect |
|---|---|
| `model.segmentation=true` | dual-task training (segmentation and classification); default is `false` |
| `augment.mode=baseline` | standard preprocessing without US-Aug |
| `data.fold=null` | use a `split` column instead of folds |
| `train.monitor=<metric>` | checkpoint selection metric; by default validation AUC for classification only and global validation Dice for dual-task |

### Segmentation

Segmentation is off by default (`model.segmentation: false` in every file under `configs/models/`), so the segmentation decoder is not built and masks are not read. To train both tasks, turn it on and point `data.mask_col` at the mask column of the CSV (`mask` by default):

```bash
python scripts/train.py --config configs/models/efficientnet_b3_usaug.yaml \
    --data_root /path/to/combined_dataset --exp_dir experiments/fold_0 \
    --opts data.fold=0 model.segmentation=true
```

With segmentation on, the loss becomes `0.4 * CE + 0.6 * (0.5 * Dice + 0.5 * BCE)`, the best checkpoint is selected by global validation Dice, and Dice and IoU (per-image mean and global) are logged during validation and reported in evaluation. This is the setting used for the paper results above. To make it the default, set `segmentation: true` in the model config.

Parameter counts:

| Model | Classification only (default) | Dual-task |
|---|---|---|
| EfficientNet-B3 | 11,059,626 | 13,522,427 |
| ResNet34 | 21,713,602 | 24,865,299 |
| DUSpeckNet | 5,635,370 | 6,522,507 |

## Evaluation

```bash
python scripts/evaluate.py --checkpoint experiments/fold_0/checkpoints/efficientnet_b3_usaug/best_model.pth \
    --data_root /path/to/combined_dataset --exp_dir experiments/fold_0 --splits val --tta
```

Results are written to `<exp_dir>/results/<model>/`:

- `<model>_<split>_metrics.json`: metrics with bootstrap 95% CIs, Youden threshold tuned on validation, MC Dropout block (metrics on mean probabilities, uncertainty statistics, Spearman correlation with error, error-detection AUC, accuracy versus coverage, uncertainty shift), TTA block, segmentation Dice and IoU (per-image mean and global), and efficiency.
- `<model>_<split>_predictions.csv`, a summary CSV and figures (ROC, PR, confusion matrix, training curves, uncertainty histogram).

### External cohort

A CSV without a `fold` or `split` column is evaluated as a single split:

```bash
python scripts/evaluate.py --checkpoint <best_model.pth> --data_root /path/to/abreast \
    --exp_dir experiments/fold_0 --splits abreast --tta --opts data.csv=manifest.csv data.fold=null
```

The Youden threshold and the uncertainty baseline are taken from the run's saved validation results.

## Multi-seed runs

Besides 5-fold cross-validation, every configuration can be trained with five seeds (7, 42, 77, 112, 147) on a fixed train/val/test split. The CSV needs a `split` column (see [`data/README.md`](data/README.md)), and folds are switched off with `data.fold=null`:

```bash
for SEED in 7 42 77 112 147; do
    python scripts/train.py --config configs/models/efficientnet_b3_usaug.yaml \
        --data_root /path/to/data --exp_dir experiments/seed_$SEED --opts seed=$SEED data.fold=null
    python scripts/evaluate.py --checkpoint experiments/seed_$SEED/checkpoints/efficientnet_b3_usaug/best_model.pth \
        --data_root /path/to/data --exp_dir experiments/seed_$SEED --splits val test --tta
done
```

Each seed writes to its own folder:

```
experiments/seed_<N>/{checkpoints,results,logs}/<model>/
```

On SLURM, `bash slurm/submit_all.sh seed` submits every configuration as a job array over the five seeds. To rerun only some of them, submit the array indices directly, for example `sbatch --array=0,2-4 slurm/train.sh resnet50_usaug seed` (index 1 is seed 42).

## Aggregating runs

After all folds or seeds finish, aggregate them for statistics across runs:

```bash
python scripts/aggregate.py --exp_root experiments --runs fold --splits val
python scripts/aggregate.py --exp_root experiments --runs seed --splits val test --expected 7 42 77 112 147
```

`--expected` lists the runs that should exist and reports any that are missing. Outputs are written to `<exp_root>/aggregate/`:

| File | Content |
|---|---|
| `run_summary.csv` | every metric per model and split: mean, std, SEM, t-based 95% CI, min, max, per-run values |
| `table_<split>_mean_std.csv` | mean ± std table |
| `pairwise_tests.csv` | paired t-test (Holm-corrected), Wilcoxon signed-rank and Cohen's dz for every model pair |
| `friedman_tests.csv` | Friedman test across models with mean ranks |
| `per_run_long.csv` | per-run values in long format |

## SLURM

Copy `slurm/env.example.sh` to `slurm/env.sh` and set your modules, environment and paths (`env.sh` is ignored by git). Then, from the repository root:

```bash
export SBATCH_ACCOUNT=<your_allocation>
bash slurm/submit_all.sh fold
```

Each configuration runs as a job array over the five folds. `bash slurm/submit_all.sh seed` instead runs five seeds (7, 42, 77, 112, 147) on a fixed split. To train with segmentation on, pass the override through `EXTRA_OPTS`:

```bash
EXTRA_OPTS="model.segmentation=true" bash slurm/submit_all.sh fold
``` To evaluate every trained run on an external cohort:

```bash
COHORT_ROOT=/path/to/abreast COHORT_NAME=abreast sbatch slurm/evaluate_external.sh
```

## Reproducibility

Splits, seeds and all hyperparameters are fixed by the configs. cuDNN benchmarking is enabled for speed, so repeated runs with the same seed can differ slightly; results are reported as mean ± std across folds or seeds.

## Citation

```bibtex
@InProceedings{IorAon_DomainSpecific_MICCAISAT2026,
        author = { Iorumbur, Aondona Moses AND Sanni, Henry Ananyi AND Raymond, Confidence},
        title = { { Domain-Specific Augmentation and Uncertainty Quantification for Robust Breast Ultrasound Lesion Segmentation and Classification } },
        booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
        year = {2026},
        publisher = {Springer Nature Switzerland},
        volume = {LNCS 17265},
        month = {pending},
        page = {pending}
}
```

## Acknowledgements

The authors thank the clinicians at the Medical Artificial Intelligence Laboratory (MAI Lab) for assembling the ABreast dataset and making it available for this study, and gratefully acknowledge RISE-MICCAI for a travel grant supporting attendance and presentation at the conference. Computing resources were provided by the Digital Research Alliance of Canada (alliancecan.ca), through the Multimodal Imaging of Neurodegenerative Diseases (MiND) Lab, Montreal Neurological Institute, McGill University, Montreal, Canada.

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
