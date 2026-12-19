#!/usr/bin/env bash
set -euo pipefail

mkdir -p outputs/02_crowding
output=$(mktemp -d outputs/02_crowding/logging_gpu_smoke.XXXXXX)
WANDB_MODE="${WANDB_MODE:-online}" uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone02.train milestone02/configs/logging_smoke.yaml --head A --paired --output "$output"
