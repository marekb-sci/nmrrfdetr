#!/usr/bin/env bash
set -euo pipefail

output=outputs/02_crowding/a_paired_followup
wide="$output/wide"
initial=outputs/02_crowding/A_paired/best.pt

uv run --project environments/gpu --locked python -m milestone02.train milestone02/configs/a_paired_wide.yaml --head A --paired --init-checkpoint "$initial" --output "$wide"
uv run --project environments/gpu --locked python -m milestone02.train milestone02/configs/a_paired_sweep.yaml --head A --paired --init-checkpoint "$wide/best.pt" --output "$output/sweep"
uv run --project environments/gpu --locked python -m milestone02.train milestone02/configs/a_paired_tail_sweep.yaml --head A --paired --init-checkpoint "$wide/best.pt" --output "$output/tail_sweep"
