#!/usr/bin/env bash
set -euo pipefail
d=${SIMCBCT_DATA:-test/test_data}
out=${SIMCBCT_OUTPUT:-output/inspection}/cli
uv run simcbct register "$d/ct.nii.gz" "$d/cbct.nii.gz" "$out/regression" --cbct-background 0 "$@"
