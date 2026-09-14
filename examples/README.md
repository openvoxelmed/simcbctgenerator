# Examples

The examples cover the main framework workflows and differentiable motion.

## Differentiable thorax motion

Run:

```bash
uv run --extra motion python examples/api_differentiable_motion_example.py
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

For camera-pose and motion optimization from projections of the real thorax CT:

```bash
uv run --extra motion python examples/api_differentiable_projector_example.py
```

This fits motion amplitudes through nearest-neighbour projections and saves
target, initial, and fitted projections plus CTs and a loss summary under
`examples/output/api_differentiable_projector/`. For the optional camera-pose
experiment, explicitly pass `--fit-pose --interpolation linear`. Nearest gather
has CT gradients but no pose autograd connection. CuPy prepares anatomy once;
the projector and optimization use PyTorch. See the
[projector guide](../docs/api/differentiable-projector.md) for tensor conventions
and the optional `--compile` flag.

To reproduce the CUDA/PyTorch nearest-neighbour comparison and gradient tests:

```bash
uv run --extra evaluation python examples/validate_projector_nearest.py --compile
```

Results are written to `examples/output/projector_nearest_validation/`.
Open `comparison_0.1mm.png` or `comparison_compiled_0.1mm.png` for the four-view
CUDA/PyTorch comparison and magnified difference maps. `report.json` includes
synchronized forward timings for CUDA, eager PyTorch, compiled PyTorch, and the
replacement simulation adapter; `ct_reference_resampled.mha` stores the actual CT
used. Use `--detector-scale 4 --steps-mm 0.1` for a 256×320 detector comparison.

The simulation pipeline uses the original CUDA implementation in
`simcbctgenerator.projector.legacy`; compiled tensor projection remains optional
because it was slower at larger detector sizes.

![Legacy CUDA versus compiled PyTorch, including signed differences](../docs/assets/projector/compiled_vs_cuda.png)

To benchmark the **original CUDA texture kernel directly through PyTorch**:

```bash
uv run --extra evaluation --extra cuda-projector python examples/benchmark_torch_cuda_projector.py --spacing-mm 0 --detector-scales 4 16 --repeats 50 --output-dir examples/output/torch_cuda_forward_native_ct
```

This checks bitwise equality, texture updates, and synchronized forward timings.
PNG comparisons, arrays, the reference CT, and `report.json` are saved in the
output directory. The binding builds with `nvcc` and Ninja. Add `--autograd` to
also time forward calls with CT and camera gradients enabled.

![Original kernel through CuPy versus PyTorch, zero difference](../docs/assets/projector/native_cuda_vs_cupy.png)

For **nearest CUDA forward, exact CT backward, and a trilinear camera surrogate**:

```bash
uv run --extra evaluation --extra cuda-projector python examples/api_native_projector_fitting.py
```

This fits camera pose and motion separately on the real thorax CT. Outputs in
`examples/output/native_projector_fitting/` include projection comparisons,
loss curves, fitted motion fields, reference/deformed CTs, and the target CT
resampled into reference space. Camera image alignment improves without full
recovery of all six pose parameters; the report includes parameter errors as
well as image losses. The existing simulation pipeline remains on legacy CUDA.

![Nearest-forward pose fitting](../docs/assets/projector/native_pose_fit.png)

![Nearest-forward motion fitting](../docs/assets/projector/native_motion_fit.png)

## Reconstruction

Run:

```bash
uv run python examples/api_pipeline_example.py
```

Use this when you want supervised reconstruction training data from the standard motion and projection pipeline.

Output:

- `examples/output/api_pipeline/cbct_simulated.mha`
- `examples/output/api_pipeline/projections_simulated.mha`
- `examples/output/api_pipeline/motion_config.json`

## Segmentation

Run:

```bash
uv sync --extra segmentation
uv run python examples/api_segmentation_example.py
```

Use this when you want a simulated CBCT together with organ labels for segmentation training.

Output:

- `examples/output/api_segmentation/cbct_simulated.mha`
- `examples/output/api_segmentation/label_mask.mha`
- `examples/output/api_segmentation/imagesTr/`
- `examples/output/api_segmentation/labelsTr/`

## Regression

Run:

```bash
uv run python examples/api_regression_example.py
```

Use this when you want aligned CT/CBCT pairs for regression workflows.

Output:

- `examples/output/api_regression/cbct.mha`
- `examples/output/api_regression/ct_registered.mha`
- `examples/output/api_regression/fov_mask.mha`
- `examples/output/api_regression/imagesTr/`
- `examples/output/api_regression/labelsTr/`

### Camera and dense motion fitting pipeline

`api_projection_fitting_pipeline.py` uses the public `ProjectionFittingPipeline`
to fit supplied log-attenuation projections. Choose `--mode pose` for camera
optimization or `--mode motion` for a smooth dense displacement field with fixed
cameras. All views in a motion fit must depict the same phase.

```bash
uv run --extra evaluation --extra cuda-projector python examples/api_projection_fitting_pipeline.py \
  --ct ct_reference.mha --projections projections.mha --geometry geometry.npz \
  --mode motion --moving-ct ct_moving.mha --output-dir output/motion_fit
```

Geometry NPZ keys are `camera_to_world` `(V,4,4)` in LPS mm and `intrinsics`
`(V,3,3)`. Projection MHA arrays are `(V,H,W)`. CT inputs are HU. The optional
moving CT must share the reference grid and is used only for resampling, not
fitting. Outputs include a projection comparison plot, fitted cameras, fields,
reference/deformed CTs and the moving CT resampled into reference space.
Without a moving CT, the resampled output is labelled as a fitted-CT round trip.
The native projector example above exports compatible inputs from the real
thorax CT, including both true and perturbed geometry NPZ files.

### White-background lung fitting animations

Two separate presentation demos use the real thorax CT and its lung label:

```bash
uv run --extra evaluation --extra cuda-projector python examples/animate_projector_fitting.py
uv run --extra evaluation --extra cuda-projector python examples/animate_motion_fitting.py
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
