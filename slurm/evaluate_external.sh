#!/bin/bash
#SBATCH --job-name=evaluate_external
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
if [ -f "$REPO/slurm/env.sh" ]; then
    source "$REPO/slurm/env.sh"
fi
: "${EXP_ROOT:?Set EXP_ROOT in slurm/env.sh}"
: "${COHORT_ROOT:?Set COHORT_ROOT to the external cohort folder}"

COHORT_CSV=${COHORT_CSV:-manifest.csv}
COHORT_IMAGES=${COHORT_IMAGES:-.}
COHORT_NAME=${COHORT_NAME:-external}
PATH_COL=${PATH_COL:-image}
LABEL_COL=${LABEL_COL:-label}
MASK_COL=${MASK_COL:-mask}
MODE=${MODE:-fold}
WORKERS=${SLURM_CPUS_PER_TASK:-8}
SHARE=$EXP_ROOT/${COHORT_NAME}_predictions

mkdir -p "$SHARE"
N_ROWS=$(( $(wc -l < "$COHORT_ROOT/$COHORT_CSV") - 1 ))
echo "External cohort $COHORT_NAME: $N_ROWS images"

DONE=0
FAILED=()
for CKPT in "$EXP_ROOT"/${MODE}_*/checkpoints/*/best_model.pth; do
    [ -f "$CKPT" ] || continue
    C=$(basename "$(dirname "$CKPT")")
    EXP=$(dirname "$(dirname "$(dirname "$CKPT")")")
    RUN=$(basename "$EXP")
    echo "=== Evaluating $C | $RUN ==="
    if python "$REPO/scripts/evaluate.py" \
        --checkpoint "$CKPT" --data_root "$COHORT_ROOT" --exp_dir "$EXP" \
        --splits "$COHORT_NAME" --tta \
        --opts data.csv="$COHORT_CSV" data.image_dir="$COHORT_IMAGES" data.fold=null \
               data.path_col="$PATH_COL" data.label_col="$LABEL_COL" data.mask_col="$MASK_COL" \
               data.num_workers=$WORKERS; then
        SRC=$(ls "$EXP/results/$C/${C}"_seed*_"${COHORT_NAME}"_shared.csv | head -n 1)
        cp "$SRC" "$SHARE/${C}_${RUN}.csv"
        DONE=$((DONE + 1))
    else
        FAILED+=("$C/$RUN")
    fi
done

echo "=== Aggregating $COHORT_NAME across ${MODE}s ==="
python "$REPO/scripts/aggregate.py" --exp_root "$EXP_ROOT" --runs "$MODE" --splits "$COHORT_NAME" \
    --out_dir "$EXP_ROOT/aggregate_$COHORT_NAME"

echo "=== Done: $DONE runs evaluated | shared CSVs in $SHARE ==="
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Failed: ${FAILED[*]}"
    exit 1
fi
