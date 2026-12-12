# CLI examples

Run from the repository root with `ct.nii.gz`, `mask.nii.gz` and `cbct.nii.gz` in `test/test_data` or `SIMCBCT_DATA`. Outputs go to `output/inspection/cli` by default. The scan scripts accept `SIMCBCT_PROTOCOL`, and all scripts accept `SIMCBCT_OUTPUT`.

```bash
bash examples/cli/run_reconstruction.sh
bash examples/cli/run_segmentation.sh
bash examples/cli/run_regression.sh
```

The first script compares scatter correction on identical frames. The second uses supplied pelvic labels without automatic segmentation. The third aligns the planning CT to the measured CBCT with rigid registration. It assumes zero padding for this case. Pass `--impact-model` and optionally `--impact-python` to add deformable alignment.

## Standalone Elastix, air cavities and organ checks

See the [setup and combined example](../../docs/api/pipelines.md#standalone-elastix-and-organ-evaluation) for the standalone Elastix plugin, optional IMPACT-Seg checks and COBRA air copying. The regression script passes these options through to `simcbct register`. Keep separate output folders for different settings.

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

For optional [pelvic sCT inference](../../docs/api/pipelines.md#optional-pelvic-sct-model), use `uv run --extra pelvis simcbct register ct.nii.gz cbct.nii.gz output/pelvis --pelvis-sct`. The model is downloaded only on request.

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
