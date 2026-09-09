"""Fit native nearest-forward projections to log-attenuation observations."""

from dataclasses import dataclass

import torch
from torch import Tensor

from simcbctgenerator.motion.field_operations import warp_volume
from .differentiable import CameraPose
from .torch_cuda import CudaProjector, prepare_differentiable_geometry


@dataclass
class ProjectionFitResult:
    camera_to_world: Tensor
    projections: Tensor
    initial_projections: Tensor
    projection_losses: list[float]
    objective_losses: list[float]
    pull_displacement: Tensor | None = None


class ProjectionFitter:
    """Fit cameras or a shared dense pull field for one motion phase.

    attenuation: CUDA float32 (D,H,W), mm^-1. volume: physical XYZ Volume.
    intrinsics: (V,3,3); cameras: (V,4,4), camera-to-world in LPS mm.
    Targets and predictions: (V,Hdet,Wdet), log attenuation, not raw counts.
    Camera backward uses the trilinear surrogate; forward stays nearest.
    """

    def __init__(self, attenuation, volume, intrinsics, detector_shape, *, step=0.1):
        assert intrinsics.ndim == 3 and intrinsics.shape[1:] == (3, 3)
        self.attenuation = attenuation.detach().contiguous()
        self.volume = volume
        self.intrinsics = intrinsics.detach()
        self.detector_shape = tuple(detector_shape)
        self.native = CudaProjector(
            self.attenuation, step=step, pose_gradient="trilinear"
        )

    def project(self, attenuation, camera_to_world):
        """Differentiable rendering, also usable with a caller's optimizer/model."""
        assert camera_to_world.shape == (len(self.intrinsics), 4, 4)
        self.native.update_volume(attenuation.contiguous())
        return torch.stack(
            [
                self.native.project(
                    prepare_differentiable_geometry(self.volume, camera, intrinsic),
                    self.detector_shape,
                )
                for camera, intrinsic in zip(camera_to_world, self.intrinsics)
            ]
        )

    def _fit(self, target, render, optimizer, steps, penalty):
        assert target.shape == (len(self.intrinsics), *self.detector_shape)
        assert steps > 0
        target = target.detach()
        with torch.no_grad():
            initial = render().detach()
        projection_losses, objective_losses = [], []
        for iteration in range(steps + 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(iteration < steps):
                prediction = render()
                data_loss = (prediction - target).square().mean()
                objective = data_loss + penalty()
            assert torch.isfinite(objective), "Non-finite fitting objective"
            projection_losses.append(data_loss.item())
            objective_losses.append(objective.item())
            if iteration < steps:
                objective.backward()
                optimizer.step()
        return prediction.detach(), initial, projection_losses, objective_losses

    def fit_pose(
        self,
        target,
        camera_to_world,
        *,
        steps=200,
        translation_lr=0.1,
        rotation_lr=0.001,
    ):
        """Fit independent six-parameter local corrections for each view."""
        assert translation_lr > 0 and rotation_lr > 0
        pose = CameraPose(camera_to_world)
        optimizer = torch.optim.Adam(
            [
                {"params": [pose.translation], "lr": translation_lr},
                {"params": [pose.rotation], "lr": rotation_lr},
            ]
        )
        outputs = self._fit(
            target,
            lambda: self.project(self.attenuation, pose()),
            optimizer,
            steps,
            lambda: 0.0,
        )
        return ProjectionFitResult(pose().detach(), *outputs)

    def fit_motion(
        self,
        target,
        camera_to_world,
        initial_pull_displacement,
        *,
        spacing_xyz,
        direction,
        steps=200,
        lr=0.1,
        smoothness=0.01,
    ):
        """Fit (D,H,W,3) LPS-mm pull vectors on the CT grid, shared by all views.

        The deformed CT samples reference CT at x + field(x). This is the
        inverse of the thorax model's reference-to-phase forward field.
        Smoothness penalizes squared spatial derivatives in physical mm.
        It does not guarantee an invertible field or unique anatomical recovery.
        """
        assert initial_pull_displacement.shape == (*self.attenuation.shape, 3)
        assert lr > 0 and smoothness > 0
        field = torch.nn.Parameter(initial_pull_displacement.detach().clone())
        cameras = camera_to_world.detach()

        def render():
            moving = warp_volume(
                self.attenuation[None, None], field, spacing_xyz, direction
            )[0, 0]
            return self.project(moving, cameras)

        def penalty():
            return smoothness * sum(
                (field.diff(dim=axis) / spacing_xyz[2 - axis]).square().mean()
                for axis in range(3)
                if field.shape[axis] > 1
            )

        outputs = self._fit(
            target, render, torch.optim.Adam([field], lr=lr), steps, penalty
        )
        return ProjectionFitResult(cameras, *outputs, field.detach())
