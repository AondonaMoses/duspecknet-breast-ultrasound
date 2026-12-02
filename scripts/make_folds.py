import argparse

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label_col", default="label")
    ap.add_argument("--positive_class", default="malignant")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    y = (df[args.label_col].astype(str).str.strip().str.lower() == args.positive_class).astype(int)
    df["fold"] = -1
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    for k, (_, val_idx) in enumerate(skf.split(df, y)):
        df.loc[df.index[val_idx], "fold"] = k
    df.to_csv(args.out, index=False)

    for k in range(args.n_folds):
        val = df["fold"] == k
        print(f"Fold {k}: train={int((~val).sum())} val={int(val.sum())} "
              f"val_{args.positive_class}={int(y[val].sum())}")


if __name__ == "__main__":
    main()
