# SimCBCTgenerator

SimCBCTGenerator uses nanodrr for projection, momo-torch for motion and RTK for FDK reconstruction. The pipelines share a scanner configuration and operate on SimpleITK images.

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

## Installation

Requires Linux (x86_64) and Python 3.13+. Projection and the default RTK reconstruction require an NVIDIA GPU with CUDA; phantom, DICOM discovery, protocol inspection, and non-GPU registration workflows run on CPU. Minimal/headless Linux systems also need `libgl1` and `libglib2.0-0` for OpenCV.

After publication, install the alpha in a fresh environment. Select the PyTorch build for your hardware first.

```bash
python -m pip install "torch>=2.9" --index-url https://download.pytorch.org/whl/cu128
python -m pip install "simcbctgenerator==2.0.0a1"
```

Optional extras include `xvi`, `segmentation`, `pelvis`, `evaluation`, `deepinv` and `all`. Standard DICOM loading and Elekta simulation work with the base installation.

For native Elekta XVI data, install `python -m pip install "simcbctgenerator[xvi]==2.0.0a1"`. Building XDRT from source requires CMake and a C++ compiler. The simulator reads the online correction from the reconstruction metadata. To apply it once before any optional registration, pass the **uncorrected** Reconstruction folder and a planning CT in its original physical frame.

```bash
simcbct register planning_ct.mha /path/to/Reconstruction output --xvi --no-rigid
```

Omit `--no-rigid` for additional rigid refinement. For already corrected images use the image path without `--xvi`. Missing or invalid correction data stops alignment.

**Rigid registration** requires SimpleElastix. Some dependencies install standard SimpleITK into the same Python module. After installing all extras, verify with `python -c "import SimpleITK as s; print(s.ElastixImageFilter())"`. If the filter is missing, install the registration build last in that environment.

```bash
python -m pip install --force-reinstall --no-deps simpleitk-simpleelastix==2.5.0.dev49
```

For local development from a repository checkout (uses `uv` and the PyTorch `cu128` index configured in `pyproject.toml`):

```bash
uv sync --locked
uv pip install --reinstall --no-deps simpleitk-simpleelastix==2.5.0.dev49
uv run simcbct --help
uv run python examples/quickstart_example.py
```

The quickstart reads `test/test_data/ct.nii.gz` or `$SIMCBCT_DATA/ct.nii.gz` and writes the reference CT, YAML and reconstruction under `output/inspection/quickstart/`. For automatic masks from a checkout, install the segmentation extra with `uv sync --extra segmentation`.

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
sim = Simulator(scanner="elekta_xvi", protocol="thorax")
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
- Each run, acquire or reconstruct output and Python `scan.save(path)` gets a reusable `<output>.simulation.yaml` file with the resolved system settings. In memory, use `sim.config.to_yaml()` or `CBCTSystemConfig.from_yaml(path)`. Keep the NPZ for identical noisy frames, seeds and motion metadata. An exported protocol alone does not capture those frames or motion.
- The V2 simulator accepts old system INIs and legacy preset names. Only the scanner settings are imported. Configure application options directly in Python or on the CLI. Patient-specific metadata YAML remains a separate input.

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

## Application pipelines

```python
import SimpleITK as sitk
from simcbctgenerator import (
    ReconstructionPipeline, RegressionPipeline, SegmentationPipeline,
    PhantomConfig, PhantomPipeline,
)

ct = sitk.ReadImage("test/test_data/ct.nii.gz")
labels = sitk.ReadImage("test/test_data/mask.nii.gz")
sim = ReconstructionPipeline(protocol="pelvis")
scan = sim.acquire(ct, seed=7)
cbct = scan.reconstruct()
sitk.WriteImage(scan.projection_image(), "detector.mha")

segment = SegmentationPipeline(["bowel", "rectum", "bladder"], simulator=sim, use_totalsegmentator=False)
dataset = segment.run(ct, mask_image=labels, output_dir="output/segmentation")
pair = RegressionPipeline(simulator=sim, use_rigid=False).run(ct, "output/pair", seed=7)

phantom = PhantomPipeline(PhantomConfig(phantom_path="test/test_data/phantom/phantom.mha"))
texture = phantom.run(ct)
```

- **Reconstruction** uses the same class as `Simulator`. Use `run(ct)` for a single CBCT, `acquire(ct)` for replay and `return_result=True` on run or reconstruct for the image and field-of-view mask.
- **Segmentation** accepts a CT or `patient=patient`. Present label IDs take precedence over patient masks. Missing IDs fall back to patient masks, then optional automatic segmentation. The default label IDs follow organ order from 1. Set `priority=[3, 7]` for explicit IDs. Larger IDs win overlaps. Labels use nearest-neighbor resampling. With motion they describe the reference anatomy. Output includes `label_mask`, `simulated_cbct`, `resampled_ct`, `fov_mask` and CT-space `organ_masks`. A directory saves the first four when available.
- **Regression** simulates a target when `cbct_image` is omitted. For an existing pair use `RegressionPipeline().run(ct, "output/pair", cbct_image=cbct)` in a common physical frame. Rigid registration is enabled by default. For deformable registration use standalone Elastix or native ITKImpact with `use_deformable=True` and a model configuration. With both off the CT is resampled to the target grid. The API returns `registered_ct`, `cbct_image`, `fov_mask` and `transform_path`. Set `crop_to_fov=False` to keep the full grid.
- **Phantom** applies a water-normalized measurement and background noise directly in image space. The measurement must contain values above the configured water threshold. The default grid is 410 × 410 × 66 at 1 × 1 × 4 mm. Use `native_grid=True` to preserve the measurement size and spacing. Pass `simulator=phantom` to segmentation for a CPU workflow. Projection physics and correction switches apply only to the projection method.

See [real-data inspection tests](examples/README.md) and [native IMPACT setup](examples/cli/README.md#native-impact-registration).

See [standalone Elastix, IMPACT-Seg evaluation and COBRA air copying](docs/api/pipelines.md#standalone-elastix-and-organ-evaluation). The pipeline evaluates the original registration and returns the air-corrected target separately as `virtual_ct`.

For optional [pelvic sCT inference](docs/api/pipelines.md#optional-pelvic-sct-model), use `uv run --extra pelvis simcbct register ct.nii.gz cbct.nii.gz output/pelvis --pelvis-sct`. The model is downloaded only on request.

Add `--itk-impact --report` to `simcbct register` for a native ITKImpact run with a local HTML review, axial contour overlays and per-organ Dice before and after deformation. See the [pelvic registration setup and example](examples/cli/README.md#pelvic-dice-report).

## Moving to V2

| Previous workflow | V2 |
| --- | --- |
| Separate pipeline executables | `simcbct run`, `acquire`, `reconstruct`, `segment`, `register`, `phantom` |
| Router and standard simulator | `Simulator` or its aliases `ReconstructionPipeline` and `ProjectionPipeline` |
| Per-view MHD folder | `scan.save("scan.npz")` for replay or `scan.projection_image()` for detector export |
| Application INI | Scanner YAML and explicit pipeline options |
| Motion imports under simcbctgenerator | Import model code from `momo` |

For measured exposure and panel dimensions use `Simulator.from_metadata("metadata.yaml", scanner="varian_obi", geometry_xml="geometry.xml")`. XML supplies per-view geometry. Keep those files for reproducibility. Use `contrast_mask=` on acquisition to request contrast suppression.

## Examples and verification

See the [examples](examples/README.md), [CLI recipes](examples/cli/README.md) and [test guide](test/README.md).

```bash
uv run pytest -q test
uv run --isolated --frozen --only-group docs mkdocs build --strict
```

## Changelog and releasing

See [CHANGELOG.md](CHANGELOG.md) for release notes.

### Maintainer release checklist

1. Ensure `momo-torch>=0.1.0,<0.2` is published on PyPI before releasing.
2. Keep the version synchronized in `pyproject.toml` and `src/simcbctgenerator/__init__.py`, update `CHANGELOG.md`, and refresh `uv.lock` with `uv lock`.
3. Verify locally before tagging:
   ```bash
   out=$(mktemp -d)
   uv build --out-dir "$out"
   uvx --from twine twine check --strict "$out"/*
   uv run pytest -q test
   uv run --isolated --frozen --only-group docs mkdocs build --strict
   ```
4. Ensure PyPI Trusted Publishing is configured for `openvoxelmed/simcbctgenerator` with workflow `publish.yml` and GitHub environment `pypi`.
5. Publish a GitHub Release tagged `v<version>` (for example `v2.0.0a1`, marked as pre-release for alpha/beta/rc). The `publish.yml` workflow verifies the tag, builds the wheel from the sdist, runs `twine check --strict`, exercises the installed wheel outside the checkout on Linux CPU, and publishes to PyPI via OIDC.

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
