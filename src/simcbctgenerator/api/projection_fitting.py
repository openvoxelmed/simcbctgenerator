###############################################################################
# simcbctgenerator
#
# Copyright 2025 Lukas Zimmermann and Michael Rauter
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###############################################################################

"""File-based camera and dense motion fitting with the native CUDA projector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import SimpleITK as sitk
import torch
from pydantic import BaseModel, Field

from simcbctgenerator.motion.field_operations import (
    compose_displacements,
    invert_displacement,
    warp_volume,
)
from simcbctgenerator.projector import Volume, attenuation_from_hu
from simcbctgenerator.projector.fitting import ProjectionFitter, ProjectionFitResult


class ProjectionFittingPipeline(BaseModel):
    """Fit supplied projections to a CT; save images, geometry and loss history.

    CT is HU. Projection MHA is (views,rows,columns) log attenuation. Geometry
    NPZ contains camera_to_world (V,4,4) and intrinsics (V,3,3), in LPS mm.
    All views must depict the same motion phase for motion fitting.
    The supplied CT grid is retained; resample it before calling if desired.
    """

    steps: int = Field(default=200, gt=0)
    step_mm: float = Field(default=0.1, gt=0)
    translation_lr: float = Field(default=0.1, gt=0)
    rotation_lr: float = Field(default=0.001, gt=0)
    motion_lr: float = Field(default=0.1, gt=0)
    smoothness: float = Field(default=0.01, ge=0)
    hu_scale: float = Field(default=53220.0, gt=0)
    device: str = "cuda"

    def _load_ct(
        self, ct_path
    ) -> tuple[sitk.Image, torch.Tensor, torch.Tensor, Volume]:
        """Return the CT image with its HU tensor, attenuation and XYZ Volume."""
        ct = sitk.ReadImage(str(ct_path), sitk.sitkFloat32)
        reference = torch.tensor(sitk.GetArrayFromImage(ct), device=self.device)
        mu = attenuation_from_hu(reference, hu_scale=self.hu_scale)
        return ct, reference, mu, Volume.from_sitk(ct, mu.cpu().numpy())

    def _load_geometry(self, geometry_path) -> tuple[torch.Tensor, torch.Tensor]:
        """Read camera_to_world (V,4,4) and intrinsics (V,3,3) from an NPZ."""
        with np.load(geometry_path) as geometry:
            cameras, intrinsics = geometry["camera_to_world"], geometry["intrinsics"]
        options = {"device": self.device, "dtype": torch.float32}
        return torch.tensor(cameras, **options), torch.tensor(intrinsics, **options)

    @staticmethod
    def _save_image(values, reference: sitk.Image, path: Path, vector=False) -> None:
        image = sitk.GetImageFromArray(values.cpu().numpy(), isVector=vector)
        image.CopyInformation(reference)
        sitk.WriteImage(image, str(path))

    def _save_motion_outputs(
        self, result, ct, mu, direction, output: Path, moving_ct_path
    ) -> float:
        """Write fitted fields and CTs; return the inverse composition RMS in mm."""
        spacing = ct.GetSpacing()
        field = result.pull_displacement
        inverse = invert_displacement(field, spacing, direction)
        moving = (
            warp_volume(mu[None, None], field, spacing, direction)[0, 0] * self.hu_scale
            - 1000
        )
        self._save_image(moving, ct, output / "ct_deformed_fitted.mha")
        self._save_image(field, ct, output / "pull_field_fitted.mha", vector=True)
        self._save_image(
            inverse, ct, output / "reference_to_phase_field.mha", vector=True
        )
        residual = compose_displacements(inverse, field, spacing, direction)
        if moving_ct_path is not None:
            moving_image = sitk.ReadImage(str(moving_ct_path), sitk.sitkFloat32)
            if (
                moving_image.GetSize() != ct.GetSize()
                or not np.allclose(moving_image.GetSpacing(), spacing)
                or not np.allclose(moving_image.GetOrigin(), ct.GetOrigin())
                or not np.allclose(moving_image.GetDirection(), ct.GetDirection())
            ):
                raise ValueError("moving CT must share the reference CT grid")
            moving = torch.tensor(
                sitk.GetArrayFromImage(moving_image), device=self.device
            )
            self._save_image(moving, ct, output / "ct_moving_target.mha")
        registered = warp_volume(moving[None, None], inverse, spacing, direction)[0, 0]
        name = (
            "ct_target_in_reference_space.mha"
            if moving_ct_path
            else "ct_fitted_roundtrip.mha"
        )
        self._save_image(registered, ct, output / name)
        return residual.square().sum(-1).mean().sqrt().item()

    def run(
        self,
        ct_path,
        projections_path,
        geometry_path,
        output_dir,
        *,
        mode: Literal["pose", "motion"],
        moving_ct_path=None,
    ) -> ProjectionFitResult:
        """Run either fit. Motion starts from zero displacement.

        Optional moving CT must already share the reference grid. It is only
        used to demonstrate resampling into reference space, never as a loss.
        Without it, the saved resampled CT is a fitted-CT round trip.
        """
        if mode not in ("pose", "motion"):
            raise ValueError("mode must be 'pose' or 'motion'")
        if moving_ct_path is not None and mode != "motion":
            raise ValueError("moving_ct_path applies to motion fitting only")
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        ct, reference, mu, volume = self._load_ct(ct_path)
        direction = np.array(ct.GetDirection()).reshape(3, 3)
        cameras, intrinsics = self._load_geometry(geometry_path)
        projection_image = sitk.ReadImage(str(projections_path), sitk.sitkFloat32)
        target = torch.tensor(
            sitk.GetArrayFromImage(projection_image), device=self.device
        )
        if target.ndim != 3:
            raise ValueError("projections must be a (views,rows,columns) stack")
        fitter = ProjectionFitter(
            mu, volume, intrinsics, target.shape[1:], step=self.step_mm
        )
        if mode == "pose":
            result = fitter.fit_pose(
                target,
                cameras,
                steps=self.steps,
                translation_lr=self.translation_lr,
                rotation_lr=self.rotation_lr,
            )
        else:
            result = fitter.fit_motion(
                target,
                cameras,
                mu.new_zeros((*mu.shape, 3)),
                spacing_xyz=ct.GetSpacing(),
                direction=direction,
                steps=self.steps,
                lr=self.motion_lr,
                smoothness=self.smoothness,
            )

        self._save_image(reference, ct, output / "ct_reference.mha")
        report = {
            "mode": mode,
            "projection_mse": result.projection_losses,
            "objective": result.objective_losses,
            "settings": self.model_dump(),
            "forward": "CUDA nearest",
            "camera_backward": "trilinear surrogate",
        }
        if mode == "motion":
            with torch.no_grad():
                report["inverse_composition_rms_mm"] = self._save_motion_outputs(
                    result, ct, mu, direction, output, moving_ct_path
                )
        for name, values in (
            ("target", target),
            ("initial", result.initial_projections),
            ("fitted", result.projections),
        ):
            self._save_image(
                values, projection_image, output / f"projections_{name}.mha"
            )
        np.savez(
            output / "geometry_fitted.npz",
            camera_to_world=result.camera_to_world.cpu().numpy(),
            intrinsics=intrinsics.cpu().numpy(),
        )
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return result
