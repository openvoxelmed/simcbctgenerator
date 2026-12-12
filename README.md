# SimCBCTgenerator

SimCBCTgenerator is a framework for generating simulated CBCT data around one main path: motion model -> projection generation -> reconstruction. It exposes that core through simple user-facing pipelines for reconstruction training, segmentation, and regression workflows.

## V2 alpha

To reconstruct a CT with one scanner preset, run the following after installation.

```bash
uv run simcbct run ct.nii.gz cbct.mha --scanner elekta_xvi
```

Choose `elekta_xvi` (default) or `varian_obi`. Both use the existing vendor geometry, beam parameters and RTK reconstruction filters. These research presets have not been independently validated against clinical protocols.

| Quality | Primary | Scatter |
| --- | --- | --- |
| `fast` | Monochromatic | One flat estimate per view |
| `balanced` (default) | Polychromatic | 4,096 QMC paths per 8 views |
| `reference` | Polychromatic | 16,384 QMC paths every view |

Use `--no-noise` or `--no-scatter` to omit an acquisition effect. The default reconstruction applies scatter subtraction when scatter was simulated and water beam-hardening correction for polychromatic projections. Scatter subtraction uses a blurred, scaled version of the simulated scatter. It does not estimate scatter independently from measured data.

### Select and fine-tune a protocol

Use a packaged system preset or the path to a custom INI. Inspect the resolved settings before acquisition with `config`.

```bash
uv run simcbct config --protocol segmentation-xvi-thorax --mas 0.8 --detector-offset -90
uv run simcbct acquire ct.nii.gz scan.npz --protocol segmentation-xvi-thorax --mas 0.8 --detector-offset -90
```

```python
from simcbctgenerator import Simulator
import SimpleITK as sitk

sim = Simulator(protocol="segmentation-xvi-thorax", mas=0.8, detector_offset=-90)
ct = sitk.ReadImage("ct.nii.gz")
cbct = sim.run(ct, seed=7)
```

- A protocol supplies the physics, geometry and reconstruction volume. The existing presets include `segmentation-synthrad-HN`, `segmentation-xvi-abdomen`, `segmentation-varian` and `reconstruction-synthrad`. The patient and motion sections of these INIs are separate from scanner settings. Pass motion explicitly.
- The protocol determines the scanner vendor. A conflicting `--scanner` is rejected. Without a protocol, select the scanner directly. An explicit quality selects simulation settings. Otherwise missing simulation options use balanced defaults.
- `--mas` is mAs per view. `--detector-offset` is signed lateral offset in mm for fixed geometry. `--kv` changes the tube potential and requests a new fluence calculation when kV changes. These overrides apply before acquisition. For finer control, pass `Simulator(config=sim.config.with_geometry(angle_increments=0.5).with_physics(mAs=1.2))`.
- Saved scans include the protocol stem and resolved settings. Changing geometry, exposure or tube potential requires a new acquisition. Reconstruction flags can be changed on replay.

### Compare corrections on identical frames

```bash
uv run simcbct acquire ct.nii.gz scan.npz --scanner varian_obi --quality balanced --seed 7
uv run simcbct reconstruct scan.npz corrected.mha
uv run simcbct reconstruct scan.npz no_scatter_correction.mha --no-scatter-correction
uv run simcbct reconstruct scan.npz uncorrected.mha --no-scatter-correction --no-beam-hardening-correction
```

The Python API keeps projections in memory. Only `save` writes an acquisition.

```python
import SimpleITK as sitk
from simcbctgenerator import Acquisition, Simulator

sim = Simulator(scanner="elekta_xvi", quality="balanced")
scan = sim.acquire(ct=sitk.ReadImage("ct.nii.gz"), seed=7)
corrected = sim.reconstruct(scan)
uncorrected = sim.reconstruct(
    scan, scatter_correction=False, beam_hardening_correction=False
)
scan.save("scan.npz")
replayed = Acquisition.load("scan.npz").reconstruct()
```

- Supply a scalar 3D CT in HU. V2 centers the scanner at the CT midpoint and returns images in isocenter-relative LPS coordinates. Resample oblique inputs before use.
- Use `motion=MotionConfig(...)` and `motion_surrogate=...` for aligned masks, or pass `--motion motion.json` with a serialized MotionConfig. Automatic mask generation requires the segmentation extra. The acquisition seed controls Poisson noise. Set the motion seed separately for timing jitter.
- `scan.frames` holds uncorrected, flood-normalized uint16 detector values in view, row, column order. Archives also include the resolved system configuration, incident counts, scatter data, water correction coefficients and motion settings. Portable archives require fixed geometry. A 360-view 1024² stack alone takes 720 MiB. Allow additional memory for scatter, float projections and reconstruction.
- For custom geometry, pass `Simulator(config=system_config)`. Use `scanner_config("varian_obi", "balanced")` as the `system_config` argument of the existing projection, segmentation or regression pipeline. Those workflows retain their file-based reconstruction. V2 replay switches belong to `Acquisition.reconstruct`.
- For existing custom Varian INI files, add `vendor = varian` under `[PhysicsConfig]`. Filtration no longer selects gantry orientation or reconstruction filters. Polychromatic pipelines now default to the shared 200 and 1500 HU material thresholds. Projection-only calls no longer reconstruct a CBCT.

## What To Use

- `ProjectionPipeline`: generate supervised reconstruction training examples from a planning CT, including simulated projections and the corresponding reconstruction target.
- `SegmentationPipeline`: generate a simulated CBCT together with organ labels for segmentation training.
- `RegressionPipeline`: generate or use a CBCT and align CT/CBCT pairs for regression training.

The package is organized into:

- `simcbctgenerator.api` for direct Python use
- `simcbctgenerator.cli` for terminal workflows
- `simcbctgenerator.patient_setup` for patient/loading setup behind the scenes

## Requirements

SimCBCTGenerator requires:

- Python 3.13
- CUDA 12
- An NVIDIA GPU with at least 8 GB of VRAM

In practice, a high-end graphics card is required for the projection and reconstruction workloads in this package.

### Windows Notes

On Windows, CuPy CUDA compilation requires the Microsoft C/C++ compiler toolchain (`cl.exe`) from Visual Studio 2019 / MSVC 2019 to work reliably with the CUDA 12 setup used by this project.

If you see an error like `cupy.cuda.compiler.CompileException` with `nvcc` returning a non-zero exit status and an `unsupported Microsoft Visual Studio version` message from `host_config.h`, check that your active `cl.exe` is the Visual Studio 2019 version.

## Installation

The editable dependency requires a sibling checkout at `../momo-torch`. From the project root, run

```bash
uv sync
```

If you want automatic organ segmentation support:

```bash
uv sync --extra segmentation
```

## Run The Main Examples

These examples use the bundled helper that downloads the dummy example data on first run.

Reconstruction:

```bash
uv run python examples/api_pipeline_example.py
```

Segmentation:

```bash
uv sync --extra segmentation
uv run python examples/api_segmentation_example.py
```

Regression:

```bash
uv run python examples/api_regression_example.py
```

## Pipeline Overview

### Reconstruction

Use `ProjectionPipeline` when you want supervised training data for reconstruction models. It is the pipeline for generating projections and the corresponding reconstructed CBCT target from a planning CT under controlled motion and acquisition settings.

```python
from simcbctgenerator import CBCTSystemConfig, ProjectionPipeline, Vendor

system_config = CBCTSystemConfig.for_vendor(Vendor.ELEKTA)
pipeline = ProjectionPipeline(vendor=Vendor.ELEKTA, gpu=True)
cbct = pipeline.run(
    ct_image=ct_image,
    system_config=system_config,
    output_dir="output/reconstruction",
)
```

### Segmentation

Use `SegmentationPipeline` when you want a simulated CBCT and matching organ labels for segmentation model training.

```python
from simcbctgenerator import CBCTSystemConfig, Vendor
from simcbctgenerator.api.segmentation import SegmentationPipeline

system_config = CBCTSystemConfig.for_vendor(Vendor.ELEKTA)
pipeline = SegmentationPipeline(
    method="standard",
    vendor=Vendor.ELEKTA,
    organ_list=["bowel", "bladder", "rectum"],
    priority=[1, 2, 3],
)
results = pipeline.run(
    ct_image=ct_image,
    system_config=system_config,
    output_dir="output/segmentation",
)
```

### Regression

Use `RegressionPipeline` when you want aligned CT/CBCT pairs for image-to-image regression workflows.

```python
from simcbctgenerator import CBCTSystemConfig, Vendor
from simcbctgenerator.api.regression import RegressionPipeline

system_config = CBCTSystemConfig.for_vendor(Vendor.ELEKTA)
pipeline = RegressionPipeline(vendor=Vendor.ELEKTA, gpu=True)
results = pipeline.run(
    ct_image=ct_image,
    simulate_cbct=True,
    system_config=system_config,
    output_dir="output/regression",
)
```

## CLI Entry Points

The same workflows are available from the terminal:

```bash
simcbct-pipeline-reconstruction --help
simcbct-pipeline-segmentation --help
simcbct-pipeline-regression --help
```

## Documentation

Install docs dependencies and build locally:

```bash
uv sync --group docs
uv run mkdocs build
```

Or serve locally:

```bash
uv run mkdocs serve
```

## Citation

If you use SimCBCTGenerator in your work, cite:

[Eliminating Registration Bias in Synthetic CT Generation: A Physics-Based Simulation Framework](https://arxiv.org/abs/2602.02130)

```bibtex
@article{zimmermann2026eliminating,
  title={Eliminating Registration Bias in Synthetic CT Generation: A Physics-Based Simulation Framework},
  author={Zimmermann, Lukas and Rauter, Michael and Schmid, Maximilian and Georg, Dietmar and Kn{\"a}usl, Barbara},
  journal={arXiv preprint arXiv:2602.02130},
  year={2026},
  doi={10.48550/arXiv.2602.02130},
  url={https://arxiv.org/abs/2602.02130}
}
```
