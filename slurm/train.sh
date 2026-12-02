#!/bin/bash
#SBATCH --job-name=duspecknet
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -e

REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
if [ -f "$REPO/slurm/env.sh" ]; then
    source "$REPO/slurm/env.sh"
fi
: "${DATA_ROOT:?Set DATA_ROOT in slurm/env.sh}"
: "${EXP_ROOT:?Set EXP_ROOT in slurm/env.sh}"

CONFIG_NAME=${1:?Usage: sbatch slurm/train.sh <config_name> [fold|seed]}
MODE=${2:-fold}
CONFIG=$REPO/configs/models/$CONFIG_NAME.yaml
TASK=${SLURM_ARRAY_TASK_ID:-0}
WORKERS=${SLURM_CPUS_PER_TASK:-8}
SEEDS=(7 42 77 112 147)

if [ "$MODE" = "fold" ]; then
    RUN=fold_$TASK
    OPTS=(data.fold=$TASK)
    SPLITS=(val)
elif [ "$MODE" = "seed" ]; then
    SEED=${SEEDS[$TASK]}
    RUN=seed_$SEED
    OPTS=(seed=$SEED data.fold=null)
    SPLITS=(val test)
else
    echo "MODE must be fold or seed" >&2
    exit 1
fi

WEIGHTS=()
if [ -n "${WEIGHTS_DIR:-}" ]; then
    WEIGHTS=(--weights_dir "$WEIGHTS_DIR")
fi

EXP=$EXP_ROOT/$RUN
mkdir -p "$EXP"

echo "=== Training: $CONFIG_NAME | $RUN ==="
python "$REPO/scripts/train.py" \
    --config "$CONFIG" --data_root "$DATA_ROOT" --exp_dir "$EXP" "${WEIGHTS[@]}" \
    --resume auto --opts "${OPTS[@]}" data.num_workers=$WORKERS ${EXTRA_OPTS:-}

echo "=== Evaluation: $CONFIG_NAME | $RUN ==="
python "$REPO/scripts/evaluate.py" \
    --checkpoint "$EXP/checkpoints/$CONFIG_NAME/best_model.pth" --data_root "$DATA_ROOT" --exp_dir "$EXP" \
    --splits "${SPLITS[@]}" --tta --opts data.num_workers=$WORKERS

echo "=== $CONFIG_NAME | $RUN done ==="
