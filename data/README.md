# Data

No images are distributed with this repository. Download each dataset from its original source and accept its terms of use.

| Dataset | Role | Notes |
|---|---|---|
| BUSI | training (5-fold CV) | normal cases excluded |
| BrEaST | training (5-fold CV) | |
| BUS-BRA | training (5-fold CV) | contains several images per patient |
| ABreast | external evaluation | point-of-care ultrasound from Nigeria and Uganda; access through MAI Lab |

## Layout

Place the training images and masks under one folder and describe them in `manifest.csv`. Paths are relative to that folder.

```
combined_dataset/
├── manifest.csv
├── images/...
└── masks/...
```

`manifest.csv` columns:

| Column | Content |
|---|---|
| `case_id` | case or patient identifier |
| `image` | relative path to the image |
| `mask` | relative path to the binary lesion mask (thresholded at 127) |
| `label` | `benign` or `malignant` |
| `source` | dataset of origin |

Example:

```
case_id,image,mask,label,source
busi_benign_001,images/busi_benign_001.png,masks/busi_benign_001.png,benign,BUSI
breast_042,images/breast_042.png,masks/breast_042.png,malignant,BrEaST
```

The combined training set used in the paper has 2,773 images (1,859 benign, 914 malignant).

## Folds

```
python scripts/make_folds.py --manifest combined_dataset/manifest.csv --out combined_dataset/manifest_folds.csv
```

This adds a `fold` column (0 to 4) from a stratified 5-fold split with seed 42, the split used in the paper. Splits are made at the image level, so some BUS-BRA patients can appear in both the training and validation folds of the same run.

## Fixed splits

For a dataset with a fixed train/val/test split, provide a CSV with a `split` column (`train`, `val`, `test`) and train with `data.fold=null`. Column names can be changed with `data.path_col`, `data.label_col` and `data.mask_col`.

## External cohort

The external cohort uses the same columns without a `fold` or `split` column. Set `data.mask_col=null` if it has no masks.
