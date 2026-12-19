#!/usr/bin/env bash
set -euo pipefail

python_cmd=(uv run --project environments/gpu --locked python)
if [[ -n ${RFDETR_PYTHON:-} ]]; then
    python_cmd=("$RFDETR_PYTHON")
fi
config=milestone02/configs/baselines.yaml
output=outputs/02_crowding

"${python_cmd[@]}" -m milestone02.train "$config" --head A --output "$output/A_single"
"${python_cmd[@]}" -m milestone02.train "$config" --head B --output "$output/B_single"
"${python_cmd[@]}" -m milestone02.train "$config" --head A --paired --output "$output/A_paired"
"${python_cmd[@]}" -m milestone02.train "$config" --head B --paired --output "$output/B_paired"
"${python_cmd[@]}" -m milestone02.compare "$output"
