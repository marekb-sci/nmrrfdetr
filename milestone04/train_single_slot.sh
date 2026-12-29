#!/usr/bin/env bash
set -euo pipefail

mkdir -p outputs/04_grid
batch=$(mktemp -d outputs/04_grid/batch.XXXXXX)
echo "Milestone 04 one-slot run in $batch"

uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone04.train milestone04/configs/single_slot_512.yaml \
    --variant M04K --batch-dir "$batch" "$@"

uv run --project environments/gpu --locked --no-sync python -m milestone04.compare \
    "$batch" --reference-run outputs/04_grid/batch.EhdZXd/M04I
