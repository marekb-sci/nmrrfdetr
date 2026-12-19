#!/usr/bin/env bash
set -euo pipefail

export WANDB_MODE="${WANDB_MODE:-online}"
output=$(mktemp -d outputs/02_crowding/b_single_shape_balance.XXXXXX)

uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone02.train milestone02/configs/b_single_shape_balance.yaml --head B \
    --init-checkpoint outputs/02_crowding/B_single/best.pt --output "$output"
