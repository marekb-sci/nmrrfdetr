#!/usr/bin/env bash
set -euo pipefail

export WANDB_MODE="${WANDB_MODE:-online}"
output=$(mktemp -d outputs/02_crowding/wide_density_comparison.XXXXXX)
config=milestone02/configs/wide_density_comparison.yaml

uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone02.train "$config" --head A \
    --init-checkpoint outputs/02_crowding/A_single/best.pt --output "$output/A_single"

uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone02.train "$config" --head B --paired \
    --init-checkpoint outputs/02_crowding/B_paired/best.pt --output "$output/B_paired"
