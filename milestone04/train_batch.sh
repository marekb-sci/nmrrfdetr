#!/usr/bin/env bash
set -euo pipefail

mkdir -p outputs/04_grid
batch=$(mktemp -d outputs/04_grid/batch.XXXXXX)
echo "Milestone 04 local batch in $batch"

for variant in M04A M04B M04C; do
    uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
        python -m milestone04.train milestone04/configs/grid_emission_512.yaml \
        --variant "$variant" --batch-dir "$batch" "$@"
done

uv run --project environments/gpu --locked --no-sync python -m milestone04.compare "$batch"
