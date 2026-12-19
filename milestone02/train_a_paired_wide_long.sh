#!/usr/bin/env bash
set -euo pipefail

uv run --project environments/gpu --locked python -m milestone02.train \
    milestone02/configs/a_paired_wide_long.yaml --head A --paired \
    --init-checkpoint outputs/02_crowding/a_paired_followup/wide/best.pt \
    --output outputs/02_crowding/a_paired_followup/wide_long
