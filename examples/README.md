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
Projection fitting will require a differentiable projector; see
[the motion API guide](../docs/api/differentiable-motion.md).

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
