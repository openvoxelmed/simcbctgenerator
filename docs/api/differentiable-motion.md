# Differentiable motion model

For the pelvis counterpart, see [differentiable pelvis motion](differentiable-pelvis.md).

The differentiable motion API separates patient-specific preprocessing from
continuous optimization. Compute morphology, connected components, signed
distance maps, and propagated anatomical direction fields once. Store them in
`FixedMotionGeometry`, then optimize only `DifferentiableThoraxAbdomenMotion`.
Install the PyTorch dependency with `pip install 'simcbctgenerator[motion]'`.
The tensor API imports independently of the legacy CUDA simulation modules and
works on CPU or CUDA. SimpleITK is loaded only when preprocessing image masks.

For a runnable real-data example, use:

```bash
uv run --extra motion python examples/api_differentiable_motion_example.py
```

It uses `test/test_data/thorax/ct.mha` and `mask.mha`, prepares direction bases
with the legacy CUDA propagation code, creates a deformed CT, and fits LR/AP/SI
amplitudes from image intensities using autograd. It saves the moving CT
resampled back into reference space, difference images, loss history, and
known versus fitted amplitudes. See
[examples](../../examples/README.md#differentiable-thorax-motion) for arguments
and output paths.

## Conventions

- Volumes: `(batch, channel, z, y, x)`.
- Fields: `(batch, z, y, x, component)` or `(z, y, x, component)`.
- Components: `(x, y, z)`.
- Spacing argument: `(x, y, z)` in mm.
- Model output: forward displacement in world/LPS mm, `y = x + u(x)`.
- `warp_volume`: pull sampling; the supplied field maps output coordinates to
  source coordinates. To deform the reference CT into moving space, use the
  **inverse** field. To resample the moving CT into reference space, use the
  model's forward field directly.
- `model.warp(reference_ct, phases)`: inverts model fields and samples the CT.
- Fitting targets: final fields from the reference phase (normally 50%) to
  every target phase, never incremental registration fields.

`FixedMotionGeometry.from_legacy_voxel_bases` is the explicit conversion
boundary for old fields. It requires the known amplitude represented by each
legacy field so voxel vectors cannot be mistaken for world-mm vectors.
This changes vector units and orientation only; it does not invert a legacy
pull field or make legacy fields equivalent to this model's forward fields.
`preprocess_fixed_geometry` validates the SimpleITK volume/mask geometry,
combines heart and aorta, computes physical signed distances, and constructs an
inferior coordinate centered between the lung and bowel extents.

## Minimal use

```python
import torch

from simcbctgenerator.motion.differentiable import (
    DifferentiableThoraxAbdomenMotion,
    FixedMotionGeometry,
    anatomical_region_masks,
    fit_patient_motion,
)

geometry = FixedMotionGeometry(
    lung_basis=lung_basis,
    heart_basis=heart_basis,
    abdomen_basis=abdomen_basis,
    lung_signed_distance=lung_sdf,
    heart_signed_distance=heart_sdf,
    abdomen_signed_distance=abdomen_sdf,
    bone_signed_distance=bone_sdf,
    inferior_coordinate_mm=inferior_coordinate,
    spacing_xyz=torch.tensor(image.GetSpacing()),
    direction_lps=torch.tensor(image.GetDirection()).reshape(3, 3),
)
model = DifferentiableThoraxAbdomenMotion(geometry, reference_phase=0.5)

phases = torch.tensor([0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
regions = anatomical_region_masks(model)
result = fit_patient_motion(model, phases, final_reference_to_phase_fields, regions=regions)
```

For SimpleITK inputs, `preprocess_fixed_geometry(image, masks, lung_basis=...,
heart_basis=..., abdomen_basis=...)` builds the distance maps and coordinates
shown above. You still supply the three anatomical bases, with shape
`(D,H,W,3)` and world/LPS displacement per mm of amplitude. They are fixed
inputs: gradients are intentionally detached when constructing the model.
For a thorax-only scan, omit `abdomen_basis` and the bowel mask during
preprocessing and pass `enable_abdomen=False` to the model constructor.
This disables abdominal motion and the spatial transition and freezes their
parameters, so a missing bowel mask does not require invented anatomy.

## Deform a CT and optimize against projections

```python
model = model.to(device="cuda", dtype=torch.float32)  # "cpu" also works
reference_ct = reference_ct.to(model.lung_basis)  # (1,1,D,H,W)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

for _ in range(100):
    optimizer.zero_grad()
    deformed_ct = model.warp(reference_ct, phases)  # (P,1,D,H,W)
    attenuation = (deformed_ct + 1000).clamp_min(0) / 53220
    predicted_projections = projector(attenuation, world_from_camera, intrinsics)
    loss = (predicted_projections - measured_projections).square().mean()
    loss.backward()
    optimizer.step()
```

Construct [TorchProjector](differentiable-projector.md) as `projector` with the
CT geometry and detector dimensions. Supply one CT volume and one set of
camera-to-world matrices and intrinsics per view. The legacy
NumPy/CuPy projection pipeline does not provide autograd.
Keep the CT, projection targets, and model on the same device
and dtype; converting predicted data to NumPy breaks the gradient path.
`fit_patient_motion` fits displacement targets; use a custom loss loop like
the above for projection targets.

The model optimizes a small set of amplitudes, timing, directions, and spatial
gates, rather than independent vectors at every voxel. `model(phases)` remains
available for composing other differentiable operations and regularizers.
The heart term follows respiratory timing; it is not an independent cardiac
cycle. This is an anatomy-conditioned model, not an exact differentiable copy
of the legacy propagation algorithm.

`model.warp` uses 20 differentiable fixed-point inverse iterations by default.
These converge for contractive displacement fields; strong gradients or folds
can make the inverse inaccurate. Use `compose_displacements(inverse, forward,
...)` to assess inversion residuals and `jacobian_determinant` to monitor folds.
Smoothness and folding penalties are available building blocks, not guarantees
of invertibility. Inverse iterations retain tensors for backward, so use small
phase batches or downsampled CTs when optimizing large volumes.

## Saving fits

Use `save_motion_checkpoint` for patient fits and
`GaussianMotionPopulation.fit` on designated training-patient parameter
records. Reload into a model with the same `reference_phase`, `enable_heart`, and `enable_abdomen`
settings; mismatches are rejected. Checkpoints include fixed geometry, so
loading also replaces the model's geometry buffers. Older checkpoints without
`model_settings` must be re-saved using their original model configuration.

The population model standardizes physical parameters,
preserves their covariance, applies explicit sampling bounds, and exports JSON.

Population coverage and downstream improvement gates require the project’s
private registered 4D-CT cohorts; the implementation provides the fitting and
export interfaces but does not claim those dataset-dependent results.
