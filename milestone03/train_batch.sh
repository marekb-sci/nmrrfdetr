#!/usr/bin/env bash
set -euo pipefail

mkdir -p outputs/03_hotspots
batch=$(mktemp -d outputs/03_hotspots/batch.XXXXXX)
echo "Milestone 03 batch in $batch"

for variant in M03A M03B M03C; do
    uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
        python -m milestone03.train milestone03/configs/hotspots_512.yaml \
        --variant "$variant" --batch-dir "$batch" "$@"
done

uv run --project environments/gpu --locked --no-sync python -m milestone03.compare "$batch"
