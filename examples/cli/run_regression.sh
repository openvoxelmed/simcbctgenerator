#!/usr/bin/env bash
set -euo pipefail
uv run python examples/synthetic.py
d=output/demo
uv run simcbct phantom "$d/ct.mha" "$d/phantom.mha" "$d/texture.mha" --native-grid
uv run simcbct register "$d/ct.mha" "$d/texture.mha" output/regression --no-rigid
