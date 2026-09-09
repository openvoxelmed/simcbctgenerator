"""File-based camera and dense motion fitting with the native CUDA projector."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import SimpleITK as sitk
import torch

from simcbctgenerator.motion.field_operations import (
    compose_displacements,
    invert_displacement,
    warp_volume,
)
from simcbctgenerator.projector import Volume, geo
from simcbctgenerator.projector.fitting import ProjectionFitter, ProjectionFitResult


@dataclass
class ProjectionFittingPipeline:
    """Fit supplied projections to a CT; save images, geometry and loss history.

    CT is HU. Projection MHA is (views,rows,columns) log attenuation. Geometry
    NPZ contains camera_to_world (V,4,4) and intrinsics (V,3,3), in LPS mm.
    All views must depict the same motion phase for motion fitting.
    The supplied CT grid is retained; resample it before calling if desired.
    """

    steps: int = 200
    step_mm: float = 0.1
    translation_lr: float = 0.1
    rotation_lr: float = 0.001
    motion_lr: float = 0.1
    smoothness: float = 0.01
    hu_scale: float = 53220.0
    device: str = "cuda"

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
        assert mode in ("pose", "motion")
        assert self.hu_scale > 0
        assert moving_ct_path is None or mode == "motion"
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        ct = sitk.ReadImage(str(ct_path), sitk.sitkFloat32)
        reference = torch.tensor(sitk.GetArrayFromImage(ct), device=self.device)
        mu = (reference + 1000).clamp_min(0) / self.hu_scale
        direction = np.array(ct.GetDirection()).reshape(3, 3)
        affine = np.eye(4)
        affine[:3, :3] = direction @ np.diag(ct.GetSpacing())
        affine[:3, 3] = ct.GetOrigin()
        volume = Volume(
            mu.cpu().numpy().transpose(2, 1, 0),
            anatomical_from_IJK=geo.FrameTransform(affine),
        )
        with np.load(geometry_path) as geometry:
            cameras = torch.tensor(
                geometry["camera_to_world"], device=self.device, dtype=torch.float32
            )
            intrinsics = torch.tensor(
                geometry["intrinsics"], device=self.device, dtype=torch.float32
            )
        projection_image = sitk.ReadImage(str(projections_path), sitk.sitkFloat32)
        target = torch.tensor(
            sitk.GetArrayFromImage(projection_image), device=self.device
        )
        assert target.ndim == 3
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

        def save_ct(values, name, vector=False):
            image = sitk.GetImageFromArray(values.cpu().numpy(), isVector=vector)
            image.CopyInformation(ct)
            sitk.WriteImage(image, str(output / name))

        save_ct(reference, "ct_reference.mha")
        report = {
            "mode": mode,
            "projection_mse": result.projection_losses,
            "objective": result.objective_losses,
            "settings": vars(self),
            "forward": "CUDA nearest",
            "camera_backward": "trilinear surrogate",
        }
        with torch.no_grad():
            if mode == "motion":
                field = result.pull_displacement
                inverse = invert_displacement(field, ct.GetSpacing(), direction)
                moving = (
                    warp_volume(mu[None, None], field, ct.GetSpacing(), direction)[0, 0]
                    * self.hu_scale
                    - 1000
                )
                save_ct(moving, "ct_deformed_fitted.mha")
                save_ct(field, "pull_field_fitted.mha", vector=True)
                save_ct(inverse, "reference_to_phase_field.mha", vector=True)
                residual = compose_displacements(
                    inverse, field, ct.GetSpacing(), direction
                )
                report["inverse_composition_rms_mm"] = (
                    residual.square().sum(-1).mean().sqrt().item()
                )
                if moving_ct_path is not None:
                    moving_image = sitk.ReadImage(str(moving_ct_path), sitk.sitkFloat32)
                    assert moving_image.GetSize() == ct.GetSize()
                    assert np.allclose(moving_image.GetSpacing(), ct.GetSpacing())
                    assert np.allclose(moving_image.GetOrigin(), ct.GetOrigin())
                    assert np.allclose(moving_image.GetDirection(), ct.GetDirection())
                    moving = torch.tensor(
                        sitk.GetArrayFromImage(moving_image), device=self.device
                    )
                    save_ct(moving, "ct_moving_target.mha")
                registered = warp_volume(
                    moving[None, None], inverse, ct.GetSpacing(), direction
                )[0, 0]
                name = (
                    "ct_target_in_reference_space.mha"
                    if moving_ct_path
                    else "ct_fitted_roundtrip.mha"
                )
                save_ct(registered, name)
        for name, values in (
            ("target", target),
            ("initial", result.initial_projections),
            ("fitted", result.projections),
        ):
            image = sitk.GetImageFromArray(values.cpu().numpy())
            image.CopyInformation(projection_image)
            sitk.WriteImage(image, str(output / f"projections_{name}.mha"))
        np.savez(
            output / "geometry_fitted.npz",
            camera_to_world=result.camera_to_world.cpu().numpy(),
            intrinsics=intrinsics.cpu().numpy(),
        )
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return result
