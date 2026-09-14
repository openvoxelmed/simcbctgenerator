"""Fit native nearest-forward projections to log-attenuation observations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from simcbctgenerator.motion.field_operations import smoothness_energy, warp_volume
from .differentiable import CameraPose
from .torch_cuda import CudaProjector, prepare_differentiable_geometry
from .volume import Volume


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

    def __init__(
        self,
        attenuation: Tensor,
        volume: Volume,
        intrinsics: Tensor,
        detector_shape: tuple[int, int],
        *,
        step: float = 0.1,
    ) -> None:
        assert intrinsics.ndim == 3 and intrinsics.shape[1:] == (3, 3)
        self.attenuation = attenuation.detach().contiguous()
        self.volume = volume
        self.intrinsics = intrinsics.detach()
        self.detector_shape = tuple(detector_shape)
        self.native = CudaProjector(
            self.attenuation, step=step, pose_gradient="trilinear"
        )

    def project(self, attenuation: Tensor, camera_to_world: Tensor) -> Tensor:
        """Differentiable rendering, also usable with a caller's optimizer/model."""
        assert camera_to_world.shape == (len(self.intrinsics), 4, 4)
        if attenuation is not self.native.volume:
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

    def _fit(
        self,
        target: Tensor,
        render: Callable[[], Tensor],
        optimizer: torch.optim.Optimizer,
        steps: int,
        penalty: Callable[[], Tensor | float],
    ) -> tuple[Tensor, Tensor, list[float], list[float]]:
        assert target.shape == (len(self.intrinsics), *self.detector_shape)
        assert steps > 0
        target = target.detach()
        initial = None
        projection_losses, objective_losses = [], []
        for iteration in range(steps + 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(iteration < steps):
                prediction = render()
                data_loss = (prediction - target).square().mean()
                objective = data_loss + penalty()
            assert torch.isfinite(objective), "Non-finite fitting objective"
            # Enabling backward leaves forward bitwise unchanged, so the first
            # prediction is also the initial state.
            if initial is None:
                initial = prediction.detach()
            projection_losses.append(data_loss.item())
            objective_losses.append(objective.item())
            if iteration < steps:
                objective.backward()
                optimizer.step()
        return prediction.detach(), initial, projection_losses, objective_losses

    def fit_pose(
        self,
        target: Tensor,
        camera_to_world: Tensor,
        *,
        steps: int = 200,
        translation_lr: float = 0.1,
        rotation_lr: float = 0.001,
    ) -> ProjectionFitResult:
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
        target: Tensor,
        camera_to_world: Tensor,
        initial_pull_displacement: Tensor,
        *,
        spacing_xyz: Sequence[float] | Tensor,
        direction: np.ndarray | Tensor,
        steps: int = 200,
        lr: float = 0.1,
        smoothness: float = 0.01,
    ) -> ProjectionFitResult:
        """Fit (D,H,W,3) LPS-mm pull vectors on the CT grid, shared by all views.

        The deformed CT samples reference CT at x + field(x). This is the
        inverse of the thorax model's reference-to-phase forward field.
        Smoothness penalizes squared spatial derivatives in physical mm.
        It does not guarantee an invertible field or unique anatomical recovery.
        """
        assert initial_pull_displacement.shape == (*self.attenuation.shape, 3)
        assert lr > 0 and smoothness >= 0
        field = torch.nn.Parameter(initial_pull_displacement.detach().clone())
        cameras = camera_to_world.detach()

        def render() -> Tensor:
            moving = warp_volume(
                self.attenuation[None, None], field, spacing_xyz, direction
            )[0, 0]
            return self.project(moving, cameras)

        def penalty() -> Tensor:
            return smoothness * smoothness_energy(field, spacing_xyz, direction)

        outputs = self._fit(
            target, render, torch.optim.Adam([field], lr=lr), steps, penalty
        )
        return ProjectionFitResult(cameras, *outputs, field.detach())
