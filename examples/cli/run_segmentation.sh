#!/usr/bin/env bash
set -euo pipefail
uv run python examples/synthetic.py
d=output/demo
uv run simcbct segment "$d/ct.mha" output/segmentation --organs left right --labels "$d/labels.mha" --no-auto-segment --protocol "$d/scan.yaml" --seed 7
