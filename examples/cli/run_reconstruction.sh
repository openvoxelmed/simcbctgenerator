#!/usr/bin/env bash
set -euo pipefail
uv run python examples/synthetic.py
d=output/demo
uv run simcbct acquire "$d/ct.mha" "$d/scan.npz" --protocol "$d/scan.yaml" --seed 7
uv run simcbct reconstruct "$d/scan.npz" "$d/corrected.mha"
uv run simcbct reconstruct "$d/scan.npz" "$d/uncorrected.mha" --no-scatter-correction --no-beam-hardening-correction
