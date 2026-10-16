# Differentiable projector

`TorchProjector` computes cone-beam line integrals using PyTorch. It supports
nearest-neighbour sampling by default, matching the legacy CUDA sampling rule.
Gradients with respect to CT values continue through a deformed CT into the
motion model or an explicitly parameterized displacement field. In this tensor
implementation, camera-pose gradients require `interpolation="linear"`, which
changes forward sampling. The native `CudaProjector` below instead preserves
nearest forward and offers an explicit trilinear **surrogate** for camera
gradients. CuPy remains available for anatomical preprocessing and the legacy
CUDA projector.

Install with `uv sync`. Imports are ordinary Python imports; there is no backend
detection or fallback. The tensor interface requires explicit shapes and devices.

## Simulation pipeline

The public `Projector` and simulation pipeline use the original CUDA texture
projector. The tensor implementation was slower at larger detectors, so it is
not the simulation default. The optional tensor simulation adapter remains in
`simcbctgenerator.projector.core`; it supports `compile=True` and an explicit
`torch_device="cpu"`. PyTorch is a base dependency.

Use `TorchProjector` or `CudaProjector` directly for autograd: the simulation adapter returns NumPy
and runs without gradients. Batched simulation cameras must share detector size.
The old `threads` parameter is accepted for call compatibility and has no effect
on the tensor adapter. The original CUDA code and its kernels remain unchanged:

```python
from simcbctgenerator.projector.legacy import Projector as LegacyProjector
```

## Original CUDA kernel through PyTorch

`simcbctgenerator.projector.torch_cuda.CudaProjector` wraps the original CUDA
texture kernels with a small C++ binding. It does not use CuPy to allocate,
update, or launch the projector. Kernel source, point textures, sample stepping,
and accumulation order in forward are unchanged. The binding supports
monochromatic and polychromatic projection, exact nearest CT gradients, and an
optional trilinear camera-gradient surrogate.

`DRRGenerator` projects with this binding, so its build dependency `ninja` is a
core dependency. A compatible CUDA toolkit with `nvcc` and a C++ compiler must
already be installed. The first
constructor builds the extension; subsequent processes use PyTorch's build cache.
Build failures propagate.

```python
from simcbctgenerator.projector.torch_cuda import CudaProjector, prepare_geometry

# attenuation_zyx: contiguous CUDA float32 tensor, shape (D,H,W)
projector = CudaProjector(attenuation_zyx, step=0.1, max_ray_length_mm=1000)
geometry = prepare_geometry(volume, camera, device=attenuation_zyx.device)
projection = projector.project(geometry, (camera.sensor_height, camera.sensor_width))
projector.update_volume(next_attenuation_zyx)
```

`volume` and `camera` are the existing `Volume` and `CameraProjection` objects.
Geometry preparation uses the legacy NumPy arithmetic to preserve float32
rounding, then uploads a packed tensor. Fixed geometry can be reused. The output
is a CUDA tensor with shape `(H,W)` and transposed storage; request `.contiguous()`
explicitly if needed. Texture updates copy device-to-device. Launches use the
current PyTorch stream; events order texture reads and writes across streams,
and destruction waits for outstanding texture use.

Run the comparison on the original-resolution thorax CT:

```bash
uv run --extra evaluation --extra cuda-projector python examples/benchmark_torch_cuda_projector.py --spacing-mm 0 --detector-scales 4 16 --repeats 50 --output-dir examples/output/torch_cuda_forward_native_ct
```

On the RTX 5080, all compared pixels were **bit-identical**, including after
volume updates. Median synchronized wall times at 0.1 mm steps:

| Work, original CT | CuPy wrapper | Native PyTorch binding |
|---|---|---|
| Four 256×320 views, geometry upload + NumPy output | 2.165 ms | 1.686 ms |
| Four 1024×1280 views, geometry upload + NumPy output | 21.541 ms | 21.002 ms |
| Texture update + one 256×320 view + NumPy output | 0.590 ms | 0.464 ms |
| Texture update + one 1024×1280 view + NumPy output | 4.988 ms | 4.855 ms |

The native binding showed no median slowdown in these runs. At the larger
detector, the small difference is within timing variability; treat it as similar
speed, not a demonstrated kernel speedup. This is the same kernel with a different
host interface. With fixed geometry and GPU outputs, the PyTorch binding took
0.599 ms and 6.397 ms respectively for four views; those timings exclude work
included in the host-output comparison. Texture copy alone was about 0.15 ms for
both wrappers. No backward pass or full motion fitting is measured here.

The original CT is `(80,359,451)` in ZYX order, spacing `(1,1,3)` mm. The report
contains min/max timings and 50 repetitions after three warmups. An additional
3 mm CT run compares 64×80, 256×320, and 1024×1280 detectors. The initial extension
build plus texture setup took 31 seconds; cached startup took 0.16 seconds.

![Identical projections from CuPy and the native PyTorch CUDA binding](../assets/projector/native_cuda_vs_cupy.png)

[Original CT timing report](../assets/projector/native_cuda_benchmark.json),
[3 mm CT timing report](../assets/projector/native_cuda_benchmark_3mm.json).

### Exact CT backward and surrogate camera backward

The native backward retraces the same ray intersections, nearest voxel choices,
and repeated float32 steps as forward. For monochromatic projection it adds
`step * upstream_gradient` to each visited voxel. Consecutive visits to a voxel
are combined before atomic accumulation. For polychromatic projection it also
differentiates the water/bone mixture and spectral logarithm; clamped nonpositive
density and saturated transmission use zero derivatives. Material thresholds
are piecewise differentiable. Spectral tables, volume bounds, and the
world-to-index affine are fixed.

CT gradients follow the input tensor through a differentiable warp to the motion
parameters or displacement field. Call `update_volume` with each new deformed
attenuation tensor, retaining its autograd graph. An in-place CT edit requires a
texture update before another projection. Each forward saves its tensor and
geometry for backward, so subsequent texture updates cannot change an earlier
forward call's gradients.

Camera gradients require **explicit** `pose_gradient="trilinear"`. Forward
remains nearest neighbour. Backward uses trilinear spatial derivatives of the
saved CT, propagates through ray normalization, and includes movement of the
entry point on the box. The integer sample count stays fixed. This is a surrogate,
not the derivative of the nearest-forward image with respect to pose, and need
not decrease the nearest loss at every optimizer step. For spectra, the spatial
surrogate is weighted by the nearest-forward spectral adjoints.

```python
from simcbctgenerator.projector import CameraPose
from simcbctgenerator.projector.torch_cuda import (
    CudaProjector, prepare_differentiable_geometry,
)

pose = CameraPose(world_from_camera[None])
projector = CudaProjector(attenuation_zyx, pose_gradient="trilinear")
optimizer = torch.optim.Adam(pose.parameters(), lr=1e-3)
for _ in range(100):
    optimizer.zero_grad()
    geometry = prepare_differentiable_geometry(volume, pose()[0], intrinsics)
    prediction = projector.project(geometry, detector_shape)
    loss = (prediction - target).square().mean()
    loss.backward()
    optimizer.step()
```

The camera-to-world matrix is `(4,4)` and intrinsics `(3,3)`, on CUDA, float32 or
float64. The geometry helper casts the packed input to float32 without detaching.
Its tensor arithmetic can round differently from legacy NumPy preparation:
use `prepare_geometry` for fixed cameras when testing bitwise legacy parity.
With identical packed input, enabling backward does not change forward pixels.

Backward supports first derivatives only. Atomic accumulation may vary slightly
between runs. Tests compare the exact CT adjoint to forward directional
derivatives, check spectral gradients by finite differences, and compare camera
gradients to an independent trilinear reference away from voxel-centre knots.
At those knots the interpolated derivative is discontinuous, so float32 and
float64 coordinates can select different one-sided slopes.

### Real-data native fitting example

```bash
uv run --extra evaluation --extra cuda-projector python examples/api_native_projector_fitting.py
```

This uses the included real thorax CT at 6 mm spacing and two 64×64 views, with
0.1 mm ray steps. It first fits six pose parameters per view with the camera
surrogate, then fits LR/AP/SI motion amplitudes with the exact CT adjoint and
fixed cameras. All targets and predictions use the original nearest CUDA forward.

In 200 iterations, nearest projection MSE decreased:

| Experiment | Initial MSE | Final MSE |
|---|---|---|
| Camera pose | 0.08895 | 0.0002513 |
| Motion | 0.001646 | 4.97e-11 |

The fitted motion amplitudes were 1.9998, 4.0003, and 10.0011 mm, versus targets
2, 4, and 10 mm. Camera image alignment improved by 99.7%, but the six true pose
parameters were **not fully recovered**: translation and rotation compensated
for each other, with about 4.5 mm residual translation in each view. A low image
loss alone is not proof of accurate camera calibration.

![Nearest-forward camera fitting with the trilinear surrogate](../assets/projector/native_pose_fit.png)

![Motion fitting with the exact nearest CT adjoint](../assets/projector/native_motion_fit.png)

Outputs under `examples/output/native_projector_fitting/` include the plots,
target/initial/fitted projection stacks, the resampled reference CT, target and
fitted deformed CTs, the fitted forward field, and the target CT resampled into
reference space. [The report](../assets/projector/native_fitting_report.json)
stores all loss histories, camera parameters, amplitudes, and timings.

On the RTX 5080, two-view forward took 0.87 ms; pose forward/backward took 4.68 ms;
motion forward/backward including CT warp took 26.47 ms. These are synchronized
medians of 20 warmed calls and exclude optimizer updates. They are separate
from the larger-detector forward-only benchmarks above.

To repeat the forward benchmark with autograd enabled:

```bash
uv run --extra evaluation --extra cuda-projector python examples/benchmark_torch_cuda_projector.py --spacing-mm 0 --detector-scales 4 16 --repeats 50 --autograd --output-dir examples/output/torch_cuda_forward_after_backward
```

After adding backward, all compared forward pixels still match CuPy bitwise.
Four-view forward medians with the original CT, 0.1 mm steps and NumPy output:

| Detector | CuPy | Native inference | Native with autograd enabled |
|---|---|---|---|
| 256×320 | 2.127 ms | 1.550 ms | 1.658 ms |
| 1024×1280 | 22.738 ms | 22.555 ms | 22.837 ms |

Autograd adds graph bookkeeping without changing the forward kernel; the larger
detector result remains within timing variability of CuPy. These timings do not
include executing backward. [Raw measurements](../assets/projector/native_autograd_forward_benchmark.json).

## Tensor interface

```python
from simcbctgenerator.projector import CameraPose, TorchProjector

projector = TorchProjector(
    volume_shape=(depth, height, width),
    detector_shape=(detector_height, detector_width),
    spacing_xyz=spacing,       # tensor (3,), mm
    origin_lps=origin,         # tensor (3,), world/LPS mm
    direction_lps=direction,   # tensor (3,3), orthonormal
    step_mm=0.1,
    max_ray_length_mm=1000.0,
    interpolation="nearest",
    ray_chunk_size=1024,
)
pose = CameraPose(world_from_camera)  # tensor (views,4,4)
projection = projector(attenuation_volume, pose(), intrinsics)
```

Inputs have one explicit batch dimension:

| Input/output | Shape | Convention |
|---|---|---|
| Attenuation volume | `(V,C,D,H,W)` | inverse millimetres, not raw HU |
| Camera transform | `(V,4,4)` | camera-to-world, rigid, world/LPS mm |
| Intrinsics | `(V,3,3)` | pinhole calibration in detector pixels |
| Projection | `(V,C,Hdet,Wdet)` | dimensionless line integral |

Supply tensors and module buffers on the same device and floating dtype.
Use `.expand(V, -1, -1, -1, -1)` explicitly to share a CT between views, and
`.expand(V, -1, -1)` to share intrinsics. Shape mismatches assert. A camera's
positive z axis points toward the detector. Detector pixel centres are
`(column + 0.5, row + 0.5)`.

Existing geometry can be used directly at the fixed-data boundary:

```python
camera = device.get_camera_projection()
world_from_camera = torch.tensor(camera.world_from_camera3d.data)[None].to(volume)
intrinsics = torch.tensor(camera.intrinsic.data)[None].to(volume)
```

Do not pass `camera.extrinsic`: that matrix maps world **to** camera. For
SimpleITK CTs, construct the volume transform from `GetOrigin()`, `GetSpacing()`,
and `GetDirection()` without recentering the CT independently of the cameras.

The existing monochromatic pipeline's attenuation conversion is
`(ct_hu + 1000).clamp_min(0) / 53220`. A different acquisition model should
provide its own calibrated attenuation values. The projector itself applies no
spectrum, scatter, noise, or intensity normalization. For monochromatic primary
transmission use `torch.exp(-projection)`.

## Test nearest-neighbour gradients

```bash
uv run --extra evaluation python examples/validate_projector_nearest.py --compile
```

This runs the unchanged CUDA projector and PyTorch nearest gather on the real
thorax CT at four oblique views, with detector offsets and a non-square detector.
It records projection differences at 1.0, 0.5, and 0.1 mm ray steps. It also
backpropagates an image loss and measures projection changes for finite camera
translations. PNG comparisons, reports, projection arrays, and the resampled
reference CT are saved under
`examples/output/projector_nearest_validation/`.

Each comparison shows four views with a shared grayscale window and a separate
signed difference scale. The compiled projector has its own figure and arrays,
since fusion can change rounding at nearest-neighbour boundaries.

![Compiled PyTorch versus legacy CUDA on the real thorax CT, 0.1 mm steps and a 256×320 detector](../assets/projector/compiled_vs_cuda.png)

[View the eager PyTorch comparison at 64×80](../assets/projector/eager_vs_cuda.png).

For a larger detector with the same physical field of view:

```bash
uv run --extra evaluation python examples/validate_projector_nearest.py --compile --steps-mm 0.1 --detector-scale 4 --output-dir examples/output/projector_nearest_validation_256
```

Measured on the included CT resampled to 3 mm, with 64×80 detectors:

| Ray step | Relative L2 projection error vs CUDA | Maximum absolute error |
|---|---|---|
| 1.0 mm | 0.0075% | 0.01060 |
| 0.5 mm | 0.0084% | 0.00787 |
| 0.1 mm | 0.0557% | 0.00788 |

CUDA projections peak around 5.01. These are measured differences, not a claim
of bitwise equivalence or an accepted clinical tolerance. Unit tests additionally
compare an anisotropic, rotated volume directly against the CUDA projector.

The gradient probe produces a nonzero CT-value gradient but `None` for camera
rotation and translation. With the CT fixed, the pose-only output does not
require grad. A 0.00001 mm pose change left pixels unchanged; larger changes
changed voxel selection and the projection. Separate tests verify nearest
projection loss can optimize displacement through the differentiable CT warp.
These observations apply to this fixed-step gather operator, not every possible
integration algorithm using piecewise-constant voxels.

## Fit camera pose with explicitly interpolated sampling

Set `interpolation="linear"` when constructing the projector for this section.
There is no hidden interpolated or surrogate backward for nearest sampling.

`CameraPose` stores a fixed initial transform and two learnable `(V,3)` tensors:
`rotation` (axis-angle radians) and `translation` (mm). It applies a local rigid
correction in the initial camera frame, rotating about the source.

```python
optimizer = torch.optim.Adam([
    {"params": [pose.rotation], "lr": 1e-3},
    {"params": [pose.translation], "lr": 1e-1},
])
for _ in range(100):
    optimizer.zero_grad()
    predicted = projector(attenuation_volume, pose(), intrinsics)
    loss = (predicted - target_projection).square().mean()
    loss.backward()
    optimizer.step()
```

## Fit motion

Hold camera geometry fixed and replace the projected volume each iteration:

```python
optimizer = torch.optim.Adam(motion.parameters(), lr=1e-2)
for _ in range(100):
    optimizer.zero_grad()
    deformed_ct = motion.warp(reference_ct, phases)
    attenuation_volume = (deformed_ct + 1000).clamp_min(0) / 53220
    predicted = projector(attenuation_volume, world_from_camera, intrinsics)
    loss = (predicted - target_projection).square().mean()
    loss.backward()
    optimizer.step()
```

Each phase-volume corresponds to one camera view. The same interface works
with a CT warped by a freely optimized displacement tensor. Such fitting needs
appropriate spatial regularization and multiple observations. Camera motion
and anatomical motion can compensate for one another, so the example fits
them in separate experiments rather than claiming joint identifiability.

## Real-data example

```bash
uv run --extra motion python examples/api_differentiable_projector_example.py
```

The default example loads `test/test_data/thorax/ct.mha` and its labels and
fits LR/AP/SI motion amplitudes using nearest-neighbour projection loss with
fixed cameras. Other motion parameters remain fixed. Targets are controlled,
noise-free projections generated from real anatomy; the optimizer is not given
the known displacement field.

The optional interpolated camera-pose experiment must be explicitly selected:

```bash
uv run --extra motion python examples/api_differentiable_projector_example.py --fit-pose --interpolation linear
```

This runs both pose and motion fitting with linear sampling. Requesting pose
fitting with nearest sampling asserts rather than silently changing sampling.

Outputs in `examples/output/api_differentiable_projector/` include:

- `pose_target.mha`, `pose_initial.mha`, `pose_fitted.mha` (only with `--fit-pose`).
- `motion_target.mha`, `motion_initial.mha`, `motion_fitted.mha`.
- `ct_reference.mha`, `ct_motion_target.mha`, `ct_motion_fitted.mha`.
- `forward_field_fitted.mha` and `fit_summary.json`.

Projection stacks use `(view,row,column)`; their third axis indexes views,
not physical z. The JSON stores camera matrices, intrinsics, loss histories,
amplitudes, and warmed forward timing. `--steps`, `--spacing-mm`,
`--detector-size`, `--device`, and input/output paths are explicit options.
CUDA is required for the existing one-time basis preparation, including when
`--device cpu` selects CPU tensor fitting.

## Sampling and performance

Measured on an NVIDIA GeForce RTX 5080, PyTorch 2.9.1+cu128, using the real
thorax CT resampled to 3 mm. Each number is the median of ten synchronized
forward calls after three warmups, **four views per call**, with NumPy output.
Volume upload, construction, compilation, and backward are excluded.

| Detector | Step | Legacy CUDA | Eager tensor API | Compiled tensor API | Compiled simulation adapter |
|---|---|---|---|---|---|
| 64×80 | 1.0 mm | 1.13 ms | 4.66 ms | 0.64 ms | 0.79 ms |
| 64×80 | 0.5 mm | 1.16 ms | 8.67 ms | 0.90 ms | 0.98 ms |
| 64×80 | 0.1 mm | 1.54 ms | 52.86 ms | 1.57 ms | 1.69 ms |
| 256×320 | 0.1 mm | 2.14 ms | 834.12 ms | 42.79 ms | 41.93 ms |

The tensor API has geometry preloaded; the simulation adapter and CUDA wrapper
include geometry conversion/upload. Both PyTorch interfaces batch the four
views; the CUDA wrapper loops over them. The simulation pipeline calls one view
at a time, so these batch timings are not full-pipeline throughput measurements.
Spectral processing, CT deformation, and volume updates are also outside this
monochromatic benchmark. Raw timings: [64×80](../assets/projector/benchmark_64.json),
[256×320](../assets/projector/benchmark_256.json).

Compilation brings the small detector close to CUDA, but at 256×320 the new
projector is still approximately **20× slower**. Eager PyTorch is substantially
slower at both sizes. The first compiled tensor call took about 100 seconds at
256×320; cache state and input shapes affect startup. Further performance work
is needed before claiming a speed-equivalent replacement for larger detectors.

Rays use the same half-voxel box and entry sample as CUDA. The sample count is
`ceil((exit-entry)/step_mm)`, each sample has full weight `step_mm`, and voxel
selection is `floor(index+0.5)` with clamped texture boundaries. This includes
the legacy full final step even when the remaining segment is shorter. There
is no midpoint shift, adaptive step, or interpolation in nearest mode.

Set `max_ray_length_mm` to the legacy kernel's actual cutoff. Without a device,
that is the positive source-to-detector distance, or 1000 mm if unspecified.
With a device, the existing wrapper uses the hypotenuse of source-to-detector
distance, detector height, and detector width. Geometry, attenuation conversion,
and cutoff must agree before comparing implementations.

The implementations are not bit-identical: CUDA advances `alpha += step` and
sums samples sequentially in float32; PyTorch constructs `entry + n*step` and
uses a parallel reduction. Camera-matrix arithmetic also differs in rounding.
Nearest selection can amplify tiny coordinate differences at voxel boundaries.
The validation script separately measures repeated-addition drift on a real
ray. These numerical differences remain a compatibility limitation.

Chunking limits working sampling tensors. By default, checkpointing also
recomputes each chunk during backward so autograd does not retain every sampling
grid. It costs extra computation. Set `checkpoint_chunks=False` explicitly when
memory permits. CT-warp autograd storage remains a separate cost.

For fixed input shapes, optionally use `torch.compile(projector, fullgraph=True)`
or run the example with `--compile`. Compilation errors propagate. Compilation
startup, warmed forward latency, and backward latency are different costs;
forward timings alone are not a claim about optimization throughput. No custom
Triton kernel or performance parity with the existing CUDA implementation is
claimed in this first implementation. Validate float32 before experimenting
with reduced precision. In linear mode, gradients are piecewise smooth and
voxel boundaries and ray tangencies need not have unique derivatives.

## Reusable fitting API and pipeline

`ProjectionFitter` exposes `fit_pose`, `fit_motion`, and a differentiable
`project` method for custom optimizers (including thorax-model parameters).
It uses the native nearest-neighbour forward and the explicit trilinear camera
surrogate described above. These helpers currently fit monochromatic log
attenuation with MSE; measured detector counts must be calibrated and converted
before calling them.

```python
from simcbctgenerator.projector.fitting import ProjectionFitter

# mu: CUDA float32 (D,H,W), attenuation in mm^-1
# volume: existing physical XYZ Volume describing the same CT grid
# cameras: CUDA (V,4,4), camera-to-world in LPS mm
# intrinsics: CUDA (V,3,3); target: CUDA (V,H,W)
fitter = ProjectionFitter(mu, volume, intrinsics, target.shape[1:], step=0.1)
pose = fitter.fit_pose(target, cameras, steps=200)
motion = fitter.fit_motion(
    target, pose.camera_to_world, mu.new_zeros((*mu.shape, 3)),
    spacing_xyz=spacing_xyz, direction=direction_lps,
    steps=200, lr=0.1, smoothness=0.01,
)
```

Run these stages as appropriate to the data: fit pose with a static CT, or fit
motion with known cameras. All motion views share **one motion phase and one
dense field**. The field has shape `(D,H,W,3)`, with LPS-mm vectors, and
pull-samples the reference CT at `x + field(x)` to produce the moving CT.
This is the inverse direction of the thorax model's reference-to-phase field.
The smoothness term is `field_operations.smoothness_energy`: the mean squared
first spatial derivative of the displacement in world coordinates, using central
differences and the CT direction cosines. It encourages smooth motion but does
not ensure invertibility. Few projections do not uniquely determine a dense field;
lower projection error alone does not establish anatomical recovery.

For file-based use:

```python
from simcbctgenerator.api import ProjectionFittingPipeline

result = ProjectionFittingPipeline(steps=200).run(
    ct_path="ct_reference.mha",             # HU, original or pre-resampled grid
    projections_path="projections.mha",   # array (V,H,W), log attenuation
    geometry_path="geometry.npz",         # camera_to_world and intrinsics keys
    output_dir="output/motion_fit",
    mode="motion",                        # or "pose"
    moving_ct_path="ct_moving.mha",        # optional, same physical grid
)
```

The pipeline saves reference CT, initial/target/fitted projections, fitted
camera matrices, settings and losses. Motion fitting also saves the fitted
deformed CT, both field directions, and the supplied moving CT resampled into
reference space. Without a moving CT, `ct_fitted_roundtrip.mha` is explicitly a
round trip of the fitted CT, not an independent registration validation.
The inverse uses fixed-point iteration; its composition RMS residual in mm is
recorded in `report.json`. Exported fitted CT intensities correspond to the
warped attenuation converted back to HU (the input conversion clips HU below
-1000). Physical spacing, origin and direction are preserved.

The executable example accepts real inputs and saves `projection_fit.png`:

```bash
uv run --extra evaluation --extra cuda-projector python examples/api_projection_fitting_pipeline.py \
    --ct ct_reference.mha --projections projections.mha --geometry geometry.npz \
    --mode motion --moving-ct ct_moving.mha --output-dir output/motion_fit
```

To reproduce a controlled experiment with the included real thorax CT, first
run `examples/api_native_projector_fitting.py`. It exports the CTs, projections,
`geometry.npz`, and perturbed `geometry_initial.npz`. Feed its `pose_target.mha`
with the perturbed geometry to pose mode, or `motion_target.mha` with the true
geometry to motion mode. Those targets are rendered from real CT data; they
are not measured detector acquisitions.

Validated with the public pipeline on the included real thorax CT at 6 mm,
two 64×64 views, a 0.1 mm ray step, and 200 Adam iterations:

| Fit | Initial projection MSE | Final projection MSE |
| --- | ---: | ---: |
| Camera pose | 0.0889487 | 0.000252106 |
| Dense motion, smoothness 0.01 | 0.00304615 | 2.46986e-7 |

![Public pipeline camera fit](../assets/projector/pipeline_pose_fit.png)
![Public pipeline dense motion fit](../assets/projector/pipeline_dense_motion_fit.png)
![CT reference, fitted deformation, target and resampled target](../assets/projector/pipeline_ct_comparison.png)

The CT plot uses central orthogonal slices with a shared HU window and physical
aspect ratios. The example saves it as `ct_comparison.png`.
Raw reports: [pose](../assets/projector/pipeline_pose_report.json) and
[dense motion](../assets/projector/pipeline_dense_motion_report.json).
