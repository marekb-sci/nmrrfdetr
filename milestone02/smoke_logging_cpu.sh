#!/usr/bin/env bash
set -euo pipefail

export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-nmr-peak-trajectories-rfdetr}"
mkdir -p outputs/02_crowding
output=$(mktemp -d outputs/02_crowding/logging_cpu_smoke.XXXXXX)
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone02.train milestone02/configs/logging_smoke.yaml \
    --head A --paired --device cpu --output "$output"
