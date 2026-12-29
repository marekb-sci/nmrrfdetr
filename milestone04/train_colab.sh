#!/usr/bin/env bash
set -euo pipefail

# Starts a new named GPU session unless --dry-run is given.
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone04.colab "$@"
