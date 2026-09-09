"""Public fitting and file pipeline exercised on the real thorax CT."""

from pathlib import Path
import json

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from simcbctgenerator.api import ProjectionFittingPipeline
from simcbctgenerator.motion.field_operations import warp_volume
from simcbctgenerator.projector import CBCT, CameraPose, Volume, geo
from simcbctgenerator.projector.fitting import ProjectionFitter

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    path = tmp_path_factory.mktemp("projection_fit")
    ct = sitk.ReadImage(
        str(Path(__file__).parent / "test_data/thorax/ct.mha"), sitk.sitkFloat32
    )
    ct = sitk.Shrink(ct, [6, 6, 2])
    sitk.WriteImage(ct, str(path / "ct.mha"))
    reference = torch.tensor(sitk.GetArrayFromImage(ct), device="cuda")
    mu = (reference + 1000).clamp_min(0) / 53220
    affine = np.eye(4)
    direction = np.array(ct.GetDirection()).reshape(3, 3)
    affine[:3, :3] = direction @ np.diag(ct.GetSpacing())
    affine[:3, 3] = ct.GetOrigin()
    volume = Volume(
        mu.cpu().numpy().transpose(2, 1, 0),
        anatomical_from_IJK=geo.FrameTransform(affine),
    )
    centre = ct.TransformContinuousIndexToPhysicalPoint(
        [(n - 1) / 2 for n in ct.GetSize()]
    )
    views = [
        CBCT(
            isocenter=geo.point(*centre),
            alpha=angle,
            beta=90,
            sensor_height=32,
            sensor_width=32,
            pixel_size=24,
            source_to_detector_distance=1000,
            source_to_isocenter_vertical_distance=650,
            rotate_camera_left=False,
        ).get_camera_projection()
        for angle in (0, 60)
    ]
    cameras = torch.tensor(
        np.stack([v.world_from_camera3d.data for v in views]),
        device="cuda",
        dtype=torch.float32,
    )
    intrinsics = torch.tensor(
        np.stack([v.intrinsic.data for v in views]), device="cuda", dtype=torch.float32
    )
    fitter = ProjectionFitter(mu, volume, intrinsics, (32, 32), step=0.5)
    np.savez(
        path / "geometry.npz",
        camera_to_world=cameras.cpu().numpy(),
        intrinsics=intrinsics.cpu().numpy(),
    )
    with torch.no_grad():
        field = mu.new_zeros((*mu.shape, 3))
        field[..., 0] = 2
        moving = warp_volume(reference[None, None], field, ct.GetSpacing(), direction)[
            0, 0
        ]
        moving_image = sitk.GetImageFromArray(moving.cpu().numpy())
        moving_image.CopyInformation(ct)
        sitk.WriteImage(moving_image, str(path / "moving.mha"))
        for name, values in (
            ("pose", mu),
            ("motion", (moving + 1000).clamp_min(0) / 53220),
        ):
            projection = fitter.project(values, cameras)
            sitk.WriteImage(
                sitk.GetImageFromArray(projection.cpu().numpy()),
                str(path / f"{name}.mha"),
            )
    return path, ct, fitter, cameras


def test_custom_optimizer_receives_pose_and_volume_gradients(scene):
    _, _, fitter, cameras = scene
    mu = fitter.attenuation.clone().requires_grad_()
    pose = CameraPose(cameras)
    fitter.project(mu, pose()).square().mean().backward()
    for gradient in (mu.grad, pose.rotation.grad, pose.translation.grad):
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


@pytest.mark.parametrize("mode", ["pose", "motion"])
def test_pipeline_reduces_loss_and_saves_physical_outputs(scene, tmp_path, mode):
    path, ct, fitter, cameras = scene
    geometry_path = path / "geometry.npz"
    if mode == "pose":
        pose = CameraPose(cameras)
        with torch.no_grad():
            pose.translation[:] = pose.translation.new_tensor([3, -2, 1])
            pose.rotation[:] = pose.rotation.new_tensor([0.006, -0.008, 0.004])
        geometry_path = tmp_path / "initial.npz"
        np.savez(
            geometry_path,
            camera_to_world=pose().detach().cpu().numpy(),
            intrinsics=fitter.intrinsics.cpu().numpy(),
        )
    result = ProjectionFittingPipeline(steps=60, step_mm=0.5).run(
        path / "ct.mha",
        path / f"{mode}.mha",
        geometry_path,
        tmp_path,
        mode=mode,
        moving_ct_path=path / "moving.mha" if mode == "motion" else None,
    )
    assert result.projection_losses[-1] < result.projection_losses[0] * 0.5
    assert len(result.projection_losses) == 61
    saved = sitk.GetArrayFromImage(
        sitk.ReadImage(str(tmp_path / "projections_fitted.mha"))
    )
    np.testing.assert_array_equal(saved, result.projections.cpu().numpy())
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["projection_mse"] == result.projection_losses
    if mode == "motion":
        assert result.pull_displacement.abs().max() > 0
        for name in (
            "ct_reference.mha",
            "ct_deformed_fitted.mha",
            "ct_target_in_reference_space.mha",
            "pull_field_fitted.mha",
            "reference_to_phase_field.mha",
        ):
            image = sitk.ReadImage(str(tmp_path / name))
            assert image.GetSize() == ct.GetSize()
            assert image.GetSpacing() == ct.GetSpacing()
            assert image.GetOrigin() == ct.GetOrigin()
            assert image.GetDirection() == ct.GetDirection()
        assert report["inverse_composition_rms_mm"] < 0.5
