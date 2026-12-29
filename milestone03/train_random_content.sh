#!/usr/bin/env bash
set -euo pipefail

uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone03.train milestone03/configs/random_content_512.yaml --variant M03D "$@"
