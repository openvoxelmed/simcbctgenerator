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

The ITKImpact 0.2.2 wheel requires Torch 2.12. To keep the simulation environment intact, use a separate interpreter. This CPU example uses [MIND R1D2](https://huggingface.co/VBoussot/impact-torchscript-models/tree/main/MIND) and a 4 mm registration grid. Only load models you trust.

```bash
uv venv --python 3.13 .venv/impact
uv pip install --python .venv/impact/bin/python 'torch==2.12.0+cpu' --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/impact/bin/python itk-impact==0.2.2
curl -fL https://huggingface.co/VBoussot/impact-torchscript-models/resolve/b0a0f9f4e75e9f768277e7e2bdcc79b08cb9fd0b/MIND/R1D2_3D.pt -o .venv/impact/mind.pt
echo "a3e42f32645721eb13a2a7f71a3682406f5d95199675e14dc062e3f01360b89d  .venv/impact/mind.pt" | sha256sum -c -
bash examples/cli/run_regression.sh --impact-model .venv/impact/mind.pt --impact-python .venv/impact/bin/python --impact-spacing 4 --impact-regularization 5
```

With a compatible ITKImpact installation in the active interpreter, omit `--impact-python`. Use `--impact-device cuda` with a CUDA-enabled registration environment. The default sampling spacing is 2 mm. Coarser spacing reduces memory use and can lose small structures.

The example increases the fine-stage regularization weight from the ITKImpact default of 1.25 to 5. On one local pelvic pair this removed nonpositive Jacobians inside the measured FOV at 4 mm spacing, with lower intensity correlation. Check each case independently. The pipeline warns about nonpositive Jacobians across the full fixed grid and retains the field for review.

```python
from simcbctgenerator import RegressionPipeline
from simcbctgenerator.registration import RegistrationConfig

config = RegistrationConfig(model_path=".venv/impact/mind.pt",
                            impact_python=".venv/impact/bin/python", spacing_mm=4, regularization=5)
pipeline = RegressionPipeline(use_deformable=True, registration_config=config)
pair = pipeline.run(ct, "output/impact", cbct_image=measured_cbct,
                    cbct_background=0, crop_to_fov=False)
```

`registration/impact_displacement.mha` stores a pull field in LPS millimetres on the full fixed CBCT grid. It samples the rigidly aligned CT when rigid registration is enabled. Keep the rigid parameters too. Check the original CT, rigid CT, warped CT, field and measured CBCT together before using a pair for training. A finite field alone cannot establish anatomical accuracy.

For optional [pelvic sCT inference](../../docs/api/pipelines.md#optional-pelvic-sct-model), use `uv run --extra pelvis simcbct register ct.nii.gz cbct.nii.gz output/pelvis --pelvis-sct`. The model is downloaded only on request.
