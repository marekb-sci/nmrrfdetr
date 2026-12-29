#!/usr/bin/env bash
set -euo pipefail

mkdir -p outputs/03_hotspots
batch=$(mktemp -d outputs/03_hotspots/batch.XXXXXX)
echo "Milestone 03 shared localization in $batch"

for variant in M03E M03F; do
    bash milestone03/train_shared_localization.sh --variant "$variant" --batch-dir "$batch" "$@"
done
