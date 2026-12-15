# Application pipelines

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
- **Regression** simulates a target when `cbct_image` is omitted. For an existing pair use `RegressionPipeline().run(ct, "output/pair", cbct_image=cbct)` in a common physical frame. Rigid registration is enabled by default. For deformable registration use native ITKImpact with `use_deformable=True` and a model configuration. With both off the CT is resampled to the target grid. The API returns `registered_ct`, `cbct_image`, `fov_mask` and `transform_path`. Set `crop_to_fov=False` to keep the full grid.
- **Phantom** applies a water-normalized measurement and background noise directly in image space. The measurement must contain values above the configured water threshold. The default grid is 410 × 410 × 66 at 1 × 1 × 4 mm. Use `native_grid=True` to preserve the measurement size and spacing. Pass `simulator=phantom` to segmentation for a CPU workflow. Projection physics and correction switches apply only to the projection method.

## Moving to V2

| Previous workflow | V2 |
| --- | --- |
| Separate pipeline executables | `simcbct run`, `acquire`, `reconstruct`, `segment`, `register`, `phantom` |
| Router and standard simulator | `Simulator` or its aliases `ReconstructionPipeline` and `ProjectionPipeline` |
| Per-view MHD folder | `scan.save("scan.npz")` for replay or `scan.projection_image()` for detector export |
| Application INI | Scanner YAML and explicit pipeline options |
| Motion imports under simcbctgenerator | Import model code from `momo` |

For measured exposure and panel dimensions use `Simulator.from_metadata("metadata.yaml", scanner="varian_obi", geometry_xml="geometry.xml")`. XML supplies per-view geometry. Keep those files for reproducibility. Use `contrast_mask=` on acquisition to request contrast suppression.

## Standalone Elastix and organ evaluation

The [Elastix 5.3.1 Ubuntu release](https://github.com/SuperElastix/elastix/releases/tag/5.3.1) includes the IMPACT plugin. Keep its `bin` and `lib` directories together. This route runs the two executables with LibTorch 2.8 and needs no Python `itk-impact` installation. The existing ITKImpact route remains available. The included parameter map is an experimental single-resolution CPU B-spline example for the MIND descriptor. Its settings differ from ITKImpact's dense optimizer.

Run from the repository root on Linux. Use trusted binaries and model files only. The runtime goes into a separate directory so the simulation environment keeps its own PyTorch.

```bash
tools=.venv/registration
mkdir -p "$tools"
curl -fL https://github.com/SuperElastix/elastix/releases/download/5.3.1/elastix-5.3.1-ubuntu.zip -o "$tools/elastix.zip"
unzip -qo "$tools/elastix.zip" -d "$tools/elastix"
uv pip install --target "$tools/runtime" --no-deps 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
curl -fL https://huggingface.co/VBoussot/impact-torchscript-models/resolve/b0a0f9f4e75e9f768277e7e2bdcc79b08cb9fd0b/MIND/R1D2_3D.pt -o "$tools/mind.pt"
echo "a3e42f32645721eb13a2a7f71a3682406f5d95199675e14dc062e3f01360b89d  $tools/mind.pt" | sha256sum -c -
bash examples/cli/run_regression.sh --impact-model "$tools/mind.pt" \
  --elastix-parameters examples/impact_mind.txt --elastix-bin "$tools/elastix/bin" \
  --libtorch-dir "$tools/runtime/torch/lib"
```

The parameter file controls the optimizer and device. The runner replaces each `ImpactModelsPathN` with the supplied single model. The transformation log and full-grid pull field are under `registration/`. The rigid step runs first unless you pass `--no-rigid` for prealigned data.

### Check the registration before copying air

Add `--impact-seg` to the registration command to run [IMPACT-Seg](https://github.com/HEMONCedric/IMPACTSeg) locally on the measured CBCT and unedited registered CT. The optional CLI uses one fine-3D fold on GPU 0. Install it separately with `uv tool install impact-seg-konfai==1.9.0` and supply the executable path after the flag if needed. Model resolution requires network access. The first run downloads weights.

Use `--ct-labels` and `--cbct-labels` to reuse full-grid IMPACT-Seg label maps. Provided maps take priority for each input. A planning CT label map must first be transformed into the fixed frame. For other label conventions supply both maps and an explicit `organs` dictionary in Python.

Inspect `organ_metrics.json` with the two label volumes. The default checks cover mobile pelvic organs and bone landmarks. Each row reports within-FOV volumes in mL, Dice and centroid separation in mm. Missing structures have null scores. Truncation and segmentation errors affect these measurements. Use independent contours or landmarks to investigate discrepancies before accepting a pair.

### Optional pelvic sCT model

For pelvic CBCT, `--pelvis-sct` predicts the air-copy source with the [published pelvic checkpoint](https://huggingface.co/zimmeryWo/simcbctgenerator-sct-model-PELVIS). The first requested run downloads the pinned TorchScript weights (about 390 MiB) and metadata to the Hugging Face cache. Inference runs locally on CUDA when available, otherwise CPU. Set `HF_HUB_OFFLINE=1` to reuse cached files without network access.

```bash
uv run --extra pelvis simcbct register test/test_data/ct.nii.gz test/test_data/cbct.nii.gz output/pelvis --cbct-background 0 --pelvis-sct
```

In Python pass `pelvis_sct=True` to `RegressionPipeline.run`. The output includes the prediction (`pelvis_sct`), blended target (`virtual_ct`) and original registration (`registered_ct`). The flag is off by default and mutually exclusive with `--air-source-hu`. Registration and optional IMPACT-Seg evaluation still use the original measured CBCT. Use a separate calibrated source for other anatomical regions.

### COBRA air-cavity target

Use `--air-source-hu` with a calibrated CBCT or corrected synthetic CT on the measured grid. The example below runs the optional predictor from a local COBRA preprocessing checkout with its own checkpoint. The measured pelvic example uses unsigned intensities and needs this correction.

```bash
uv run python examples/cobra_air_source.py ../COBRA/preprocessing
bash examples/cli/run_regression.sh --air-source-hu output/inspection/qc/cobra_sct.mha --impact-seg
```

Combine these flags with either registration backend. Adapted from COBRA preprocessing `VirtualCTCreator` at revision `8b21539`, this step identifies internal air below −250 HU, removes components smaller than 20 mm³ and blends only around differences with a 3 mm margin and a 100 HU cap. The adaptation uses per-axis spacing and a common body and FOV constraint. It estimates the body by thresholding and filling axial holes unless `--body-mask` is supplied. For thoracic cases provide `--lung-mask` or IMPACT-Seg maps for lung exclusion. Inspect these masks before using the target.

`virtual_ct.mha` is a separate regression target. `registered_ct.mha` stays unedited. Inspect `ct_air.mha`, `cbct_air.mha` and `air_weight.mha` to see where copying occurred. The edited target contains information from the input CBCT. Keep it separate from independent validation references.

```python
from simcbctgenerator import RegressionPipeline
from simcbctgenerator.registration import RegistrationConfig

config = RegistrationConfig(
    model_path=".venv/registration/mind.pt",
    elastix_parameters="examples/impact_mind.txt",
    elastix_bin=".venv/registration/elastix/bin",
    libtorch_dir=".venv/registration/runtime/torch/lib",
)
pair = RegressionPipeline(use_deformable=True, registration_config=config).run(
    ct, "output/pair", cbct_image=measured_cbct, cbct_background=0,
    air_source_hu=corrected_cbct, impact_seg_executable="impact-seg-konfai",
    crop_to_fov=False,
)
print(pair["organ_metrics"])
```

## Native IMPACT registration

Rigid alignment uses SimpleElastix. To add deformable alignment, supply a trusted single-output 3D TorchScript model. The [ITKImpact module](https://pypi.org/project/itk-impact/0.2.2/) computes a coarse displacement and refines it with Adam. This is a different optimizer from the former elastix B-spline configuration. The previous container's fallback parameter map used Mattes mutual information.

The ITKImpact 0.2.2 wheel requires Torch 2.12. To keep the simulation environment intact, use a separate interpreter. This CPU example uses [MIND R1D2](https://huggingface.co/VBoussot/impact-torchscript-models/tree/main/MIND) and a 2 mm registration grid. Only load models you trust.

```bash
uv venv --python 3.13 .venv/impact
uv pip install --python .venv/impact/bin/python 'torch==2.12.0+cpu' --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/impact/bin/python itk-impact==0.2.2
uv tool install impact-seg-konfai==1.9.0
```

With a compatible ITKImpact installation in the active interpreter, omit `--impact-python`. Use `--impact-device cuda` with a CUDA-enabled registration environment. The default sampling spacing is 2 mm. Coarser spacing reduces memory use and can lose small structures.

The example increases the fine-stage regularization weight from the ITKImpact default of 1.25 to 5. On one local pelvic pair this removed nonpositive Jacobians inside the measured FOV at 4 mm spacing, with lower intensity correlation. Check each case independently. The pipeline warns about nonpositive Jacobians across the full fixed grid and retains the field for review.

```python
from simcbctgenerator import RegressionPipeline
from simcbctgenerator.registration import RegistrationConfig
from simcbctgenerator.registration.impact import mind_model

config = RegistrationConfig(model_path=mind_model(),
                            impact_python=".venv/impact/bin/python", spacing_mm=2, regularization=5)
pipeline = RegressionPipeline(use_deformable=True, registration_config=config)
pair = pipeline.run(ct, "output/impact", cbct_image=measured_cbct,
                    cbct_background=0, crop_to_fov=False)
```

`registration/impact_displacement.mha` stores a pull field in LPS millimetres on the full fixed CBCT grid. It samples the rigidly aligned CT when rigid registration is enabled. Keep the rigid parameters too. Check the original CT, rigid CT, warped CT, field and measured CBCT together before using a pair for training. A finite field alone cannot establish anatomical accuracy.

### Pelvic Dice report

Use `--itk-impact` for native deformable registration with the pinned MIND descriptor. Add `--report` to run IMPACT-Seg on the measured CBCT and registered CT, plus the rigid CT when both stages run. The report uses the full common FOV before cropping and scores the unedited registration. Optional `--pelvis-sct` creates a separate air-corrected target. Both the MIND descriptor and pelvic sCT weights are retrieved through the Hugging Face cache.

After installing the registration interpreter and IMPACT-Seg, run

```bash
uv run --extra pelvis simcbct register test/test_data/ct.nii.gz test/test_data/cbct.nii.gz output/pelvic-review \
  --cbct-background 0 --itk-impact --impact-python .venv/impact/bin/python \
  --impact-spacing 2 --impact-regularization 5 --pelvis-sct --report
```

Use `--cbct-background 0` only for scans with zero padding. The rigid optimizer excludes exterior padding when you specify its value. Enclosed voxels with the same value remain inside the mask.

Open `output/pelvic-review/report.html` locally. Use the slice slider to compare measured CBCT with registered CT and, for two-stage runs, the rigid CT. Click an organ overlay to jump to its slice. The self-contained file contains patient slices, so handle it like the source data. Cyan outlines the registered CT labels and orange outlines the CBCT labels. Each panel shows the axial slice with the largest combined label area. Dice is calculated over the full 3D FOV. The console prints the scores and the directory contains `organ_metrics.json` and, when available, `rigid_metrics.json`.

Review the bladder, small intestine, colon, prostate and seminal vesicles separately from the hip bones, femurs and sacrum. IMPACT-Seg fine-3D has no separate rectum class. Colon overlap cannot establish rectal alignment. Missing labels are marked N/A. A score of zero means both labels were present with no overlap. The scores reflect model agreement and need visual review, especially for small or truncated organs.

Python callers can pass `report=True` to `RegressionPipeline.run`. Set `impact_seg_executable` to override the default `impact-seg-konfai` command. The CLI equivalent is `--impact-seg /path/to/impact-seg-konfai`. Use `--report` alone for a rigid-only review. Without the report flag, registration keeps its existing behavior.


## Native Elekta XVI alignment

Install the `xvi` extra to use the published XDRT 0.2.2.dev0 decoder. It builds a native library with CMake and a C++ compiler. The previous LFetty fork at `6414885` also parsed an XVI Reconstruction directory and exported a DICOM series. Upstream exposes `XVIFile` instead of `XVIReconstruction`, lacks the fork's DICOM writer and does not accept its `clip` option. SimCBCTGenerator now handles those responsibilities locally. The decoder's XDR ScanToSiddon orientation and the online correction are separate inputs.

```bash
simcbct register planning_ct.mha /path/to/Reconstruction output --xvi --no-rigid
```

This applies the recorded correction once. Use a planning CT with its original physical origin and an uncorrected reconstruction. Omit `--no-rigid` to refine registration after prealignment. For a corrected image pass the image file without `--xvi`.

```python
import SimpleITK as sitk
from pathlib import Path
from simcbctgenerator import RegressionPipeline
from simcbctgenerator.preprocessing.elekta_cbct_exporter import get_sitk_image_from_xvi

cbct, _, correction = get_sitk_image_from_xvi(
    Path("Reconstruction"), apply_correction=False, return_transform=True
)
if cbct is None:
    raise FileNotFoundError("No XVI scan")
result = RegressionPipeline(use_rigid=False).run(
    sitk.ReadImage("planning_ct.mha"), "output", cbct, xvi_transform=correction
)
```

The loader reads the 16 column-major values in `[ALIGNMENT] OnlineToRefTransformCorrection`. It retains the previous scanner-axis conversion, small-angle rotation approximation and cm-to-mm translation. Regression uses the inverse transform to sample CT on the CBCT grid before further registration. Any later saved registration parameters refer to the prealigned CT. Preserve the recorded matrix separately for replay. A missing correction is allowed for raw viewing only. Invalid alignment values or missing ScanToSiddon geometry cause an error. Verify alignment on representative scanner exports before using a new acquisition protocol.
