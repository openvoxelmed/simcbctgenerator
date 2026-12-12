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
