# Projector

Projections are rendered with [nanodrr](https://github.com/eigenvivek/nanodrr).
It marches each ray through the CT with trilinear interpolation, using
`n_samples` points over the part of the ray inside the volume (default 500), and
differentiates the projection with respect to both the CT and the camera pose.
All coordinates are world/LPS millimetres, CT values are attenuation in mm^-1,
camera matrices map camera to world, and pixel centres are (column+0.5, row+0.5).

## Simulation

`DRRGenerator` renders every view through `NanoProjector` without gradients:

```python
from simcbctgenerator.projector import NanoProjector

projector = NanoProjector(attenuation_zyx, world_from_ijk, sdd=1536.0)
line_integrals = projector.project(cbct.get_camera_projection())  # (H, W)
projector.update_volume(moving_attenuation_zyx)  # e.g. the next motion state
```

`world_from_ijk` is the CT's 4x4 LPS affine with ijk = xyz. With `spectral_data`,
the attenuation is split into water and bone, linearly between `T1` and `T2`,
each material is rendered separately, and the projection is
`-log sum_k s_k exp(-L_water r_water[k] - L_bone r_bone[k])`.

## Fitting

`ProjectionFitter` renders a batch of views and fits camera poses or a dense
pull field shared by all views:

```python
from simcbctgenerator.projector import CameraPose
from simcbctgenerator.projector.fitting import ProjectionFitter

fitter = ProjectionFitter(attenuation_zyx, volume, intrinsics, (H, W))  # intrinsics (V,3,3)
pose = CameraPose(camera_to_world)  # (V,4,4) with learnable corrections
loss = (fitter.project(attenuation_zyx, pose()) - target).square().mean()
loss.backward()  # gradients reach pose.rotation, pose.translation and the CT
```

`fit_pose` and `fit_motion` wrap this loop, and `ProjectionFittingPipeline`
runs it from files (`simcbctgenerator.api`).

Volume gradients use atomic adds, so they are not bitwise deterministic. With
`torch.use_deterministic_algorithms(True)`, nanodrr falls back to its slower
`grid_sample` backend.
