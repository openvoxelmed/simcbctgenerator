#!/usr/bin/env bash
set -euo pipefail
d=${SIMCBCT_DATA:-test/test_data}
out=${SIMCBCT_OUTPUT:-output/inspection}/cli
uv run simcbct acquire "$d/ct.nii.gz" "$out/scan.npz" --protocol "${SIMCBCT_PROTOCOL:-pelvis}" --seed 7
uv run simcbct reconstruct "$out/scan.npz" "$out/corrected.mha"
uv run simcbct reconstruct "$out/scan.npz" "$out/no_scatter_correction.mha" --no-scatter-correction
