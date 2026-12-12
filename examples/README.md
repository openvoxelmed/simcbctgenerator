# Examples

## Real-data functional tests

Use the local inspection case under `test/test_data` or set `SIMCBCT_DATA` to a directory with the same layout. The images are excluded from Git. The original shared pelvic inputs are [CT](https://drive.google.com/file/d/1_-21jA2ayIAa1FuwW-6O1anqmF5E9_9k/view), [labels](https://drive.google.com/file/d/1TNr9E3lpNsRTkqpCd7xBnZL5ovnc9PCz/view) and [CBCT](https://drive.google.com/file/d/1AhsZ8Q93TVK4ncLlhSHpnYieMvdiTeK3/view). The thoracic case and measured phantom are separate local inputs.

Run a script from the repository root with `uv run python examples/quickstart_example.py` or run all five with the command below. Results stay in `output/inspection/` for review in 3D Slicer. Set `SIMCBCT_OUTPUT` to keep different runs separate. Repeated runs replace files of the same name. Allow about 1.5 GiB for these examples.

```bash
SIMCBCT_REAL=1 uv run pytest -q test/test_pipelines.py -k real_examples
```

| Script | Required files | What to inspect |
| --- | --- | --- |
| `quickstart_example.py` | `ct.nii.gz` | Overlay `quickstart/reference_ct.mha` and `cbct.mha` in physical coordinates. |
| `api_pipeline_example.py` | `ct.nii.gz` | Compare `reconstruction/scatter_correction_True.mha` and `scatter_correction_False.mha` with the same window. Replay `scan.npz` to change corrections. |
| `api_segmentation_example.py` | `ct.nii.gz`, `mask.nii.gz` | Overlay `segmentation/label_mask.mha` on `simulated_cbct.mha`. The pelvic protocol expects bowel 1, rectum 2 and bladder 3. |
| `api_regression_example.py` | `ct.nii.gz`, `cbct.nii.gz` | Inspect `regression/registered_ct.mha` against the measured `cbct_image.mha`. The example assumes zero padding outside the measured FOV. |
| `multi_organ_segmentation.py` | `thorax/ct.mha`, `thorax/mask.mha`, `phantom/phantom.mha` | Check `phantom/label_mask.mha` against the simulated image. Labels are heart 1, aorta 2, lung 3 and spine 4. |

The first three use CUDA and the full Elekta pelvis protocol by default. Override with `SIMCBCT_PROTOCOL` (preset or YAML). The last two run on CPU. The synthetic fixture remains available for fast automated tests. Missing real data produces an error when inspection tests are enabled.

See the [CLI examples](cli/README.md) for registration setup.

## Differentiable thorax motion

Run:

```bash
uv run python examples/api_differentiable_motion_example.py --ct ct.mha --labels mask.mha
```

Uses the real CT and organ labels in `test/test_data/thorax/ct.mha` and
`mask.mha`. It prepares anatomical direction bases once and constructs the
differentiable model in thorax-only mode. It then:

1. Uses a known motion to create a deformed CT from the real reference CT.
2. Starts a second model with incorrect LR/AP/SI amplitudes.
3. Fits those amplitudes using CT intensity loss and `loss.backward()`.
4. Saves the deformed CT resampled into reference space using the fitted field.

The optimizer receives image intensities, not the known displacement field.
Timing, heart motion, and spatial bases stay fixed for this single-pair example.
CUDA is required for the existing direction
propagation; use `--device cpu` to run the subsequent PyTorch model on CPU.
The example resamples to 3 mm spacing and runs 100 Adam steps by default.

Output in `examples/output/api_differentiable_motion/`:

- `ct_reference.mha`: reference CT on the working grid.
- `ct_deformed.mha`: moving CT before alignment.
- `ct_initial_in_reference.mha`: alignment using the initial parameters.
- `ct_fitted_in_reference.mha`: alignment after optimization.
- `difference_before.mha`, `difference_after.mha`: signed HU differences from reference.
- `forward_field_known.mha`, `forward_field_fitted.mha`: world/LPS mm vectors.
- `fit_mask.mha`: region used for fitting and reporting image error.
- `loss_history.csv`: image loss and amplitude gradients at each step.
- `fit_summary.json`: initial, known, and fitted amplitudes and alignment errors.

Open the CTs and fields in 3D Slicer or ITK-SNAP. For another real scan, pass
`--ct /path/ct.mha --labels /path/mask.mha`; labels must be 1=heart, 2=aorta,
3=lung, 4=spine. `--spacing-mm`, `--steps`, `--learning-rate`, and `--output-dir`
are configurable.

Compare `ct_reference.mha`, `ct_deformed.mha`, and `ct_fitted_in_reference.mha`.
The reference-to-moving forward field is the pull field needed to sample the
moving image on the reference grid. Generating the moving image from the
reference instead requires the inverse field, which `model.warp` computes.

The experiment demonstrates image-based differentiability using real anatomy
and a controlled deformation. Interpolation and approximate inversion introduce
round-trip error, so exact image or parameter recovery is not expected. The
summary includes the error from resampling with the known field for comparison.
For fitting against projections, use the example below.

## Differentiable projection fitting

Projections are rendered with [nanodrr](https://github.com/eigenvivek/nanodrr)
(trilinear, `n_samples` per ray), which differentiates both the CT and the
camera pose. `ProjectionFitter` fits camera poses or a dense motion field to
supplied projections; see the pipeline and animation examples below and the
[projector guide](../docs/api/differentiable-projector.md).

### Camera and dense motion fitting pipeline

`api_projection_fitting_pipeline.py` uses the public `ProjectionFittingPipeline`
to fit supplied log-attenuation projections. Choose `--mode pose` for camera
optimization or `--mode motion` for a smooth dense displacement field with fixed
cameras. All views in a motion fit must depict the same phase.

```bash
uv run --extra evaluation python examples/api_projection_fitting_pipeline.py \
  --ct ct_reference.mha --projections projections.mha --geometry geometry.npz \
  --mode motion --moving-ct ct_moving.mha --output-dir output/motion_fit
```

Geometry NPZ keys are `camera_to_world` `(V,4,4)` in LPS mm and `intrinsics`
`(V,3,3)`. Projection MHA arrays are `(V,H,W)`. CT inputs are HU. The optional
moving CT must share the reference grid and is used only for resampling, not
fitting. Outputs include a projection comparison plot, fitted cameras, fields,
reference/deformed CTs and the moving CT resampled into reference space.
Without a moving CT, the resampled output is labelled as a fitted-CT round trip.

### White-background lung fitting animations

Two separate presentation demos use the real thorax CT and its lung label:

```bash
uv run --extra evaluation python examples/animate_projector_fitting.py
uv run --extra evaluation python examples/animate_motion_fitting.py
```

Both produce a 1600×900 looping GIF with translucent lungs and a faint reference-body outline,
a loss curve on the right, and **one true lateral projection** shown as
target/current/absolute error. Only these three labels, the loss axes and the
MSE/reduction readout are displayed; the projection panels are enlarged.
Image and error scales stay fixed. Every frame
uses actual optimization states. Targets are rendered from the real CT, not
measured detector acquisitions. The supplied segmentation (label 3) defines
the lung surface; no bone isosurface is shown.

- **Camera fitting:** starts with a 62 mm local translation and approximately
  12° rotation. The CT stays fixed while pose changes. The main 3D scene includes the moving
  camera cone, source trajectory and reference cone; there is no minimap. Output:
  `output/animated_projector_fitting/camera_fitting.gif`.
- **Motion fitting:** keeps the lateral camera fixed and optimizes the thorax
  model's three breathing amplitudes plus four overlapping local deformation
  coefficients, changing its displacement field asymmetrically. The target is
  fixed throughout fitting; no random jitter is added to the loss or animation.
  A differentiable spatial filter smooths sharp field transitions before warping
  (27 mm support at the default spacing). Target/fitted minimum Jacobian
  determinants are recorded in the summary to check for folds. The teal
  lung surface follows that field in physical millimetres; pale orange shows
  the target. This is model-parameter fitting, not unconstrained dense-field
  optimization. Output: `output/animated_motion_fitting/motion_fitting.gif`.

A single lateral image does not uniquely establish the pose or 3D motion.
The demos show projection alignment without claiming unique parameter recovery.

Both scripts save endpoint PNGs, a resampled reference CT, `optimization.npz`
and a summary. Motion also exports target/fitted deformed CTs, the fitted
forward field, and target CT resampled back into reference space. The shared
`projector_animation_scene.py` contains only example loading and drawing code;
the production projector API is unchanged.

Options: `--ct`, `--labels`, `--spacing-mm` (3), `--detector-size` (128), `--steps`
(350 for either demo), `--frames` (81), `--fps` (10), and `--output-dir`.
Paths show optimization steps, not an acquisition orbit. CUDA/Ninja are needed
for fitting; Matplotlib, Pillow and scikit-image render the GIFs.
