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

## Compare corrections on identical frames

```bash
uv run simcbct acquire output/demo/ct.mha scan.npz --scanner varian_obi --quality balanced --seed 7
uv run simcbct reconstruct scan.npz corrected.mha
uv run simcbct reconstruct scan.npz no_scatter_correction.mha --no-scatter-correction
uv run simcbct reconstruct scan.npz uncorrected.mha --no-scatter-correction --no-beam-hardening-correction
```

The Python API keeps projections in memory. Only `save` writes an acquisition.

```python
import SimpleITK as sitk
from simcbctgenerator import Acquisition, Simulator

sim = Simulator(scanner="elekta_xvi", quality="balanced")
scan = sim.acquire(ct=sitk.ReadImage("output/demo/ct.mha"), seed=7)
corrected = sim.reconstruct(scan)
uncorrected = sim.reconstruct(
    scan, scatter_correction=False, beam_hardening_correction=False
)
scan.save("scan.npz")
replayed = Acquisition.load("scan.npz").reconstruct()
```

- Supply a scalar 3D CT in HU or a loaded patient. V2 uses the patient isocenter when available, otherwise the CT midpoint, and returns images in isocenter-relative LPS coordinates. Resample oblique inputs before use.
- Use `motion=MotionConfig(...)` and `motion_surrogate=...` for aligned masks, or pass `--motion motion.json` with a serialized MotionConfig. Automatic mask generation requires the segmentation extra. The acquisition seed controls Poisson noise. Set the motion seed separately for timing jitter.
- `scan.frames` holds uncorrected, flood-normalized uint16 detector values in view, row, column order. Archives also include the resolved system configuration, incident counts, scatter data, water correction coefficients and motion settings. Portable archives require fixed geometry. A 360-view 1024² stack alone takes 720 MiB. Allow additional memory for scatter, float projections and reconstruction.
