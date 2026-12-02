#!/bin/bash
set -e

MODE=${1:-fold}
CONFIGS=(efficientnet_b3_usaug efficientnet_b3_baseline resnet50_usaug resnet50_baseline resnet34_baseline duspecknet)

mkdir -p logs
for C in "${CONFIGS[@]}"; do
    sbatch --job-name="${C}_${MODE}" slurm/train.sh "$C" "$MODE"
done
