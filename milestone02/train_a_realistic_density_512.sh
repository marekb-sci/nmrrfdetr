#!/usr/bin/env bash
set -euo pipefail

export WANDB_MODE="${WANDB_MODE:-online}"
mkdir -p outputs/02_crowding/realistic_density_512
output=$(mktemp -d outputs/02_crowding/realistic_density_512/training.XXXXXX)
config=milestone02/configs/a_realistic_density_512.yaml
checkpoint=outputs/02_crowding/wide_density_comparison.1tv6o4/A_single/best.pt

uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone02.train_realistic_density "$config" \
    --init-checkpoint "$checkpoint" --output "$output/A_single"

uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone02.train_realistic_density "$config" --paired \
    --init-checkpoint "$checkpoint" --batch-size-from "$output/A_single/batch_probe.json" \
    --output "$output/A_paired"
