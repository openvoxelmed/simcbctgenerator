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

### Load a DICOM planning case

Point the simulator at one directory. The reader scans nested folders without requiring file extensions, scanner-specific names, or an XVI installation.

```bash
uv run simcbct dicom ./case
uv run simcbct run ./case cbct.mha --scanner elekta_xvi --protocol pelvis
```

Discovery lists the CT Series Instance UID and the SOP Instance UIDs of any linked RTSTRUCT and RTPLAN. The reader follows explicit series and image references from the structure set and the structure set reference from the plan. It never uses folder order to choose a plan. With more than one candidate, specify `--series-uid`, `--struct-uid` or `--plan-uid` as needed.

```python
from simcbctgenerator import Patient, Simulator, discover_dicom

cases = discover_dicom("./case")
patient = Patient.from_dicom(
    "./case",
    structures={"lung": "Lungs", "heart": "Heart", "spine": "Vertebrae"},
    auto_segment=False,
)
sim = Simulator(scanner="varian_obi", protocol="pelvis")
scan = sim.acquire(patient)
```

- The loader supports conventional single-frame CT slices on a regular grid, closed planar RTSTRUCT contours, and RTPLAN with one common beam isocenter. Without a linked plan the CT midpoint is used. DICOM SEG, enhanced CT, dose files and registration objects are outside this loader's scope. Native XVI files retain their separate importer.
- For multiple matches, pass `series_uid=`, `struct_uid=` or `plan_uid=` to `Patient.from_dicom`. Scanner and simulation settings are selected independently of the DICOM vendor.
- The optional `structures` mapping translates canonical names to case-insensitive ROI names. The loader also looks for `lung`, `heart`, `spine` and `bowel` by name. Supply `masks={"heart": heart_image}` on the original LPS CT grid to override an RTSTRUCT mask.
- When motion is enabled, explicit motion masks take priority, followed by patient masks. Automatic segmentation fills missing organs only. Use `--no-auto-segment` or `auto_segment=False` to require supplied motion masks.

### Select and fine-tune a protocol

List scanner protocols, inspect settings without loading the projector, then reuse the exported YAML.

```bash
uv run simcbct protocols
uv run simcbct config --scanner elekta_xvi --protocol pelvis --mas 0.8 --yaml > my_scan.yaml
uv run simcbct acquire ct.nii.gz scan.npz --protocol my_scan.yaml --detector-offset -90
```

```python
from simcbctgenerator import Simulator
import SimpleITK as sitk

sim = Simulator(scanner="elekta_xvi", protocol="pelvis", mas=0.8, detector_offset=-90)
cbct = sim.run(sitk.ReadImage("ct.nii.gz"), seed=7)
```

To design a protocol from scanner defaults, create a YAML file with only the settings you want to change. To start from an existing protocol, export it with the command above.

```yaml
schema_version: 2
scanner: elekta_xvi
name: example
quality: balanced
physics:
  kv: 120
  mas: 0.8
  scatter_correction: true
  water_correction: true
geometry:
  detector_offset: -90
  angle_increments: 0.5
reconstruction:
  recon_size: [410, 66, 410]
  recon_origin: [-204.5, -130, -204.5]
  recon_spacing: [1, 4, 1]
```

- Scanner settings come from [scanners](src/simcbctgenerator/configs/scanners). [Protocols](src/simcbctgenerator/configs/protocols) set exposure, geometry and reconstruction, and [quality presets](src/simcbctgenerator/configs/simulation) control sampling. The Elekta abdomen and thorax protocols share the same scanner settings. Motion is supplied separately.
- Explicit protocol fields override implicit quality defaults. An explicit CLI or API quality overrides the corresponding simulation settings. Direct exposure and offset overrides apply last. A conflicting scanner is rejected.
- Use lowercase keys, numeric values without quotes, and `true` or `false`. Unknown and duplicate keys, anchors, unsupported schema versions and invalid dimensions fail before acquisition. Distances are in mm, angles in degrees and `mas` is mAs per view. Changing kV with `--kv` clears the previous calibrated photon flux.
- Every CLI output and Python `scan.save(path)` gets a reusable `<output>.simulation.yaml` file with the resolved system settings. In memory, use `sim.config.to_yaml()` or `CBCTSystemConfig.from_yaml(path)`. Keep the NPZ for identical noisy frames, seeds and motion metadata. An exported protocol alone does not capture those frames or motion.
- The V2 simulator accepts old system INIs and legacy preset names. Existing patient loading, phantom and registration workflows retain their application INIs. Patient-specific metadata YAML remains a separate input.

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

- Supply a scalar 3D CT in HU or a loaded patient. V2 uses the patient isocenter when available, otherwise the CT midpoint, and returns images in isocenter-relative LPS coordinates. Resample oblique inputs before use.
- Use `motion=MotionConfig(...)` and `motion_surrogate=...` for aligned masks, or pass `--motion motion.json` with a serialized MotionConfig. Automatic mask generation requires the segmentation extra. The acquisition seed controls Poisson noise. Set the motion seed separately for timing jitter.
- `scan.frames` holds uncorrected, flood-normalized uint16 detector values in view, row, column order. Archives also include the resolved system configuration, incident counts, scatter data, water correction coefficients and motion settings. Portable archives require fixed geometry. A 360-view 1024² stack alone takes 720 MiB. Allow additional memory for scatter, float projections and reconstruction.
- For custom geometry, pass `Simulator(config=system_config)`. Use `scanner_config("varian_obi", "balanced")` as the `system_config` argument of the existing projection, segmentation or regression pipeline. Those workflows retain their file-based reconstruction. V2 replay switches belong to `Acquisition.reconstruct`.
- For existing custom Varian INI files, add `vendor = varian` under `[PhysicsConfig]`. Filtration no longer selects gantry orientation or reconstruction filters. Polychromatic pipelines now default to the shared 200 and 1500 HU material thresholds. Projection-only calls no longer reconstruct a CBCT.

## What To Use

- `ReconstructionPipeline` generates projections and reconstruction training pairs. The original `ProjectionPipeline` name remains available as an alias.
- `SegmentationPipeline`: generate a simulated CBCT together with organ labels for segmentation training.
- `RegressionPipeline`: generate or use a CBCT and align CT/CBCT pairs for regression training.

The application pipelines use the following modules.

- `simcbctgenerator.api` for direct Python use
- `simcbctgenerator.cli` for terminal workflows
- `simcbctgenerator.patient_setup` for patient/loading setup behind the scenes

## Requirements

SimCBCTGenerator requires:

- Python 3.13
- CUDA 12
- An NVIDIA GPU with at least 8 GB of VRAM

In practice, a high-end graphics card is required for the projection and reconstruction workloads in this package.

## Installation

The editable dependency requires a sibling checkout at `../momo-torch`. From the project root, run

```bash
uv sync
```

PyTorch and momo-torch are included. Contrast suppression runs in PyTorch. For native Elekta XVI file import use `uv sync --extra xvi`. Simulating the Elekta scanner from a CT does not require that extra.

For automatic organ segmentation, run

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
