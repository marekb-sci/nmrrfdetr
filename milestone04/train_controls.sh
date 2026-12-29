#!/usr/bin/env bash
set -euo pipefail

mkdir -p outputs/04_grid
batch=$(mktemp -d outputs/04_grid/batch.XXXXXX)
echo "Milestone 04 original-grid controls in $batch"

for variant in M04G M04H; do
    uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
        python -m milestone04.train milestone04/configs/continuation_512.yaml \
        --variant "$variant" --batch-dir "$batch" "$@"
done

uv run --project environments/gpu --locked --no-sync python -m milestone04.compare "$batch"
