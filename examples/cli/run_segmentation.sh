#!/usr/bin/env bash
set -euo pipefail
d=${SIMCBCT_DATA:-test/test_data}
out=${SIMCBCT_OUTPUT:-output/inspection}/cli
uv run simcbct segment "$d/ct.nii.gz" "$out/segmentation" --organs bowel rectum bladder --labels "$d/mask.nii.gz" --no-auto-segment --protocol "${SIMCBCT_PROTOCOL:-pelvis}" --seed 7
