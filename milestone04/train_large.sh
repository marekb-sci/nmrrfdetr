#!/usr/bin/env bash
set -euo pipefail

uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone04.train milestone04/configs/grid_emission_512.yaml --variant M04D "$@"
