#!/usr/bin/env bash
set -euo pipefail

output=outputs/02_crowding/a_paired_followup/wide_density_4h
if [[ -e "$output" ]]; then
    echo "Run directory already exists: $output" >&2
    exit 1
fi

wandb_args=()
case "${WANDB_MODE:-disabled}" in
    online|offline) wandb_args=(--with wandb==0.28.2) ;;
esac

uv run --project environments/gpu --locked --no-sync "${wandb_args[@]}" \
    python -m milestone02.train milestone02/configs/a_paired_wide_density_4h.yaml \
    --head A --paired \
    --init-checkpoint outputs/02_crowding/a_paired_followup/wide_long/best.pt \
    --output "$output"
