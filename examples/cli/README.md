# CLI examples

Run from the repository root. Each script creates a small synthetic case in `output/demo` and overwrites its own demo outputs. Reconstruction and segmentation require CUDA. The regression script uses a CPU phantom and an already aligned pair.

```bash
bash examples/cli/run_reconstruction.sh
bash examples/cli/run_segmentation.sh
bash examples/cli/run_regression.sh
```

To run the individual commands after generating the inputs, use

```bash
uv run python examples/synthetic.py
d=output/demo
uv run simcbct run "$d/ct.mha" "$d/cbct.mha" --protocol "$d/scan.yaml"
uv run simcbct segment "$d/ct.mha" output/segmentation --organs left right --labels "$d/labels.mha" --no-auto-segment --protocol "$d/scan.yaml"
uv run simcbct phantom "$d/ct.mha" "$d/phantom.mha" "$d/texture.mha" --native-grid
uv run simcbct register "$d/ct.mha" "$d/texture.mha" output/regression --no-rigid
```

Use `simcbct register` with rigid registration enabled for unaligned pairs. It writes `registered_ct.mha`, `cbct_image.mha` and `fov_mask.mha`. Use `simcbct COMMAND --help` for the available options.
