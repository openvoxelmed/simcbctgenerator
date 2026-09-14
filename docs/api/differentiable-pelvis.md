# Differentiable pelvis motion

`DifferentiablePelvisMotion` provides the pelvis counterpart of the
thorax/abdomen model. It reuses the existing pelvis direction propagation,
bowel surrogate, and no-deformation regions, then optimizes continuous motion
parameters in PyTorch. Its tensor operations support CPU and CUDA; one-time
legacy anatomy preprocessing requires CUDA/CuPy.

```python
from simcbctgenerator.motion.differentiable import (
    DifferentiablePelvisMotion, PelvisMotionInitialValues,
    preprocess_pelvis_geometry,
)

# SimpleITK CT and a nonempty bowel surrogate on exactly the same lattice.
geometry = preprocess_pelvis_geometry(ct, bowel_mask)
model = DifferentiablePelvisMotion(
    geometry, reference_phase=0.5,
    initial=PelvisMotionInitialValues(ap_amplitude_mm=3),
).cuda()

forward_fields = model(phases)          # (P,D,H,W,3), world/LPS mm
moving_volumes = model.warp(reference, phases)  # (P,C,D,H,W)
```

The fields map reference coordinates to phase coordinates. `warp` inverts them
before pull sampling, retaining gradients to both motion parameters and voxel
values. The reference phase has exactly zero displacement. For attenuation
volumes, use `padding_mode="zeros"` to represent air outside the grid.

Learnable parameters are LR/AP/SI amplitude scales, a global phase offset,
inhale/exhale exponents, surrogate support extent/blend width, and the
no-deformation blend width. Fixed anatomy has zero displacement; a cubic
smoothstep joins the fixed region to mobile tissue. Anatomical inputs are
detached once and stored as model buffers.

This is a differentiable reformulation, not bitwise legacy motion. Propagated
direction components are rotated from image axes to world/LPS without a voxel
spacing multiplier. The new amplitudes are in physical mm. The legacy hard,
amplitude-dependent support becomes a separate smooth learnable support. The
legacy application uses voxel pull displacements; its existing simulation path
is unchanged. Image grids and field conventions must not be mixed.

## Fit motion

For projection fitting, use `model.warp` followed by the existing
`CudaProjector`, then backpropagate the projection loss. Geometry and CT can be
held fixed while optimizing selected motion parameters. The native projector's
exact voxel adjoint propagates through the CT warp to the pelvis parameters.

For fitting supplied displacement fields, the shared `fit_patient_motion`,
`motion_loss`, `anatomical_region_masks`, and checkpoint APIs accept this model.
Pelvis regions are `whole_surrogate`, `shell`, `core`, and `fixed`.
Checkpoints reject incompatible reference phases or model types.
`simcbct-recon.FixedMotionOperator.from_model` also accepts the model directly.

```bash
uv run --extra segmentation --extra evaluation --extra cuda-projector \
  python examples/api_differentiable_pelvis_example.py \
  --ct /path/to/pelvic_ct.mha --surrogate /path/to/bowel_mask.mha
```

Omit `--surrogate` to generate it with the existing TotalSegmentator pipeline.
The example creates controlled projections from pelvic anatomy and recovers an
AP amplitude initialized at 1 mm toward a known 3 mm target. It saves projection
stacks, the fitted field and warped volume, model state, and a JSON report.
This validates the gradient path, not fitting measured clinical motion.

## Native CUDA validation

On the downloaded COBRA2026 Elekta A002 registered CT resampled to 6 mm, the
existing automatic bowel surrogate and legacy pelvis preprocessing were used
to generate controlled projections at four phases and two cameras per phase.
With only AP amplitude trainable, 120 Adam steps recovered **3.003655 mm** from
a 1 mm initialization toward the known 3 mm target. Projection MSE decreased
from approximately 1.04e-4 to below 1e-9. The minimum sampled fitted Jacobian
was 0.7447; maximum inverse-composition RMS was below 2e-7 mm.

The run used the RTX 5080 and the original native nearest CUDA projector.
Artifacts are under `examples/output/pelvis_a002_native_fit/`. This test uses
simulated projections from real pelvic anatomy, not the case's measured
projections. The full motion/projector regression selection passed 52 tests.

## Limits

This remains the existing model's periodic, surrogate-driven pelvic deformation.
It does not model arbitrary bowel peristalsis, gas changes, or bladder filling.
Fixed direction preprocessing and segmentation are not differentiated. Fitting
support, amplitudes, phase, and voxel values together is potentially ambiguous;
start with constrained parameter subsets. Check deformation Jacobians and
inverse-composition residuals: this parameterization does not prevent folding,
and a small inverse residual alone is insufficient.
