"""Physical geometry, gradients, and optimization tests for the tensor projector."""

import pytest
import torch
from torch.func import functional_call

from simcbctgenerator.motion.field_operations import warp_volume
from simcbctgenerator.projector import CameraPose, TorchProjector


def scene(*, checkpoint_chunks=True, ray_chunk_size=5, interpolation="linear"):
    shape = (5, 6, 7)
    projector = TorchProjector(
        shape,
        (3, 4),
        spacing_xyz=torch.ones(3, dtype=torch.float64),
        origin_lps=torch.zeros(3, dtype=torch.float64),
        direction_lps=torch.eye(3, dtype=torch.float64),
        step_mm=0.4,
        ray_chunk_size=ray_chunk_size,
        checkpoint_chunks=checkpoint_chunks,
        interpolation=interpolation,
    )
    z, y, x = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float64) for n in shape), indexing="ij"
    )
    volume = (
        torch.exp(-((x - 2.2) ** 2 + (y - 3.1) ** 2 + (z - 1.4) ** 2) / 3) + 0.2 * x / 7
    )[None, None]
    base = torch.eye(4, dtype=torch.float64)[None]
    base[0, :3, 3] = torch.tensor([2.8, 2.6, -9.0])
    intrinsics = torch.tensor(
        [[[15.0, 0.0, 2.0], [0.0, 15.0, 1.5], [0.0, 0.0, 1.0]]], dtype=torch.float64
    )
    return projector, volume, base, intrinsics


def test_constant_attenuation_preserves_cuda_full_final_step():
    projector = TorchProjector(
        (5, 3, 4),
        (1, 1),
        spacing_xyz=torch.tensor([1.0, 2.0, 3.0]),
        origin_lps=torch.zeros(3),
        direction_lps=torch.eye(3),
        step_mm=0.8,
    )
    base = torch.eye(4)[None]
    base[0, :3, 3] = torch.tensor([1.0, 2.0, -10.0])
    intrinsics = torch.tensor([[[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]])
    volume = torch.full((1, 1, 5, 3, 4), 0.02, requires_grad=True)
    integral = projector(volume, base, intrinsics)
    assert integral.item() == pytest.approx(0.02 * 19 * 0.8, abs=1e-6)
    integral.sum().backward()
    assert volume.grad.sum().item() == pytest.approx(19 * 0.8, abs=1e-5)


def test_world_origin_spacing_and_direction_preserve_projection():
    projector, volume, base, intrinsics = scene()
    angle = torch.tensor(0.6, dtype=torch.float64)
    c, s = torch.cos(angle), torch.sin(angle)
    direction = torch.tensor(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float64
    )
    origin = torch.tensor([20.0, -40.0, 11.0], dtype=torch.float64)
    transform = torch.eye(4, dtype=torch.float64)
    transform[:3, :3] = direction
    transform[:3, 3] = origin
    rotated = TorchProjector(
        projector.volume_shape,
        projector.detector_shape,
        spacing_xyz=torch.ones(3, dtype=torch.float64),
        origin_lps=origin,
        direction_lps=direction,
        step_mm=0.4,
        interpolation="linear",
    )
    assert torch.allclose(
        projector(volume, base, intrinsics),
        rotated(volume, transform @ base, intrinsics),
        atol=1e-10,
    )


@pytest.mark.parametrize("source", [[100.0, 2.0, -9.0], [2.0, 2.0, 100.0]])
def test_missed_and_behind_source_rays_have_zero_integrals_and_finite_gradients(source):
    projector, volume, base, intrinsics = scene()
    base[0, :3, 3] = torch.tensor(source)
    pose = CameraPose(base)
    volume.requires_grad_()
    result = projector(volume, pose(), intrinsics)
    assert torch.count_nonzero(result) == 0
    result.sum().backward()
    assert torch.isfinite(volume.grad).all()
    assert torch.isfinite(pose.rotation.grad).all()
    assert torch.isfinite(pose.translation.grad).all()


def test_volume_intrinsics_and_all_six_pose_gradients_match_finite_differences():
    projector, volume, base, intrinsics = scene()
    pose = CameraPose(base)
    volume.requires_grad_()
    intrinsics.requires_grad_()
    rotation = torch.tensor(
        [[0.02, -0.03, 0.01]], dtype=torch.float64, requires_grad=True
    )
    translation = torch.tensor(
        [[0.1, -0.2, 0.05]], dtype=torch.float64, requires_grad=True
    )

    def render(values, angles, shift, calibration):
        matrix = functional_call(pose, {"rotation": angles, "translation": shift}, ())
        return projector(values, matrix, calibration)

    assert torch.autograd.gradcheck(
        render, (volume, rotation, translation, intrinsics), fast_mode=True, atol=1e-5
    )
    render(volume, rotation, translation, intrinsics).square().sum().backward()
    assert torch.all(rotation.grad.abs() > 1e-8)
    assert torch.all(translation.grad.abs() > 1e-8)


def test_rotation_at_zero_has_finite_nonzero_gradients():
    projector, volume, base, intrinsics = scene()
    pose = CameraPose(base)
    projector(volume, pose(), intrinsics).square().sum().backward()
    assert torch.isfinite(pose.rotation.grad).all()
    assert torch.all(pose.rotation.grad.abs() > 1e-8)


def test_batches_channels_and_checkpoint_chunks_match_values_and_gradients():
    outputs, gradients = [], []
    for checkpoint_chunks, chunk_size in [(False, 12), (True, 5)]:
        projector, volume, base, intrinsics = scene(
            checkpoint_chunks=checkpoint_chunks, ray_chunk_size=chunk_size
        )
        volume = volume.repeat(2, 2, 1, 1, 1).requires_grad_()
        pose = CameraPose(base.repeat(2, 1, 1))
        output = projector(volume, pose(), intrinsics.expand(2, -1, -1))
        assert output.shape == (2, 2, 3, 4)
        outputs.append(output)
        gradients.append(
            torch.autograd.grad(
                output.square().sum(), (volume, pose.rotation, pose.translation)
            )
        )
    assert torch.allclose(*outputs)
    for actual, expected in zip(*gradients, strict=True):
        assert torch.allclose(actual, expected, atol=1e-10)


def test_pose_optimization_reduces_projection_loss():
    projector, volume, base, intrinsics = scene()
    pose = CameraPose(base)
    with torch.no_grad():
        target = projector(volume, base, intrinsics)
        pose.translation.copy_(torch.tensor([[0.4, -0.3, 0.2]]))
        pose.rotation.copy_(torch.tensor([[0.02, -0.015, 0.025]]))
    optimizer = torch.optim.Adam(
        [
            {"params": [pose.rotation], "lr": 0.002},
            {"params": [pose.translation], "lr": 0.02},
        ]
    )
    initial = None
    for _ in range(80):
        optimizer.zero_grad()
        loss = (projector(volume, pose(), intrinsics) - target).square().mean()
        if initial is None:
            initial = loss.item()
        loss.backward()
        optimizer.step()
    assert loss.item() < initial * 0.02


@pytest.mark.parametrize("interpolation", ["nearest", "linear"])
def test_projection_loss_optimizes_displacement_through_ct_warp(interpolation):
    projector, reference, base, intrinsics = scene(interpolation=interpolation)
    basis = torch.zeros(*reference.shape[2:], 3, dtype=reference.dtype)
    basis[..., 0] = 1
    spacing, direction = (
        torch.ones(3, dtype=reference.dtype),
        torch.eye(3, dtype=reference.dtype),
    )
    with torch.no_grad():
        target_ct = warp_volume(reference, basis * 0.6, spacing, direction)
        target = projector(target_ct, base, intrinsics)
    amplitude = torch.nn.Parameter(torch.tensor(0.1, dtype=reference.dtype))
    optimizer = torch.optim.Adam([amplitude], lr=0.04)
    for _ in range(80):
        optimizer.zero_grad()
        moving = warp_volume(reference, amplitude * basis, spacing, direction)
        loss = (projector(moving, base, intrinsics) - target).square().mean()
        loss.backward()
        assert torch.isfinite(amplitude.grad)
        optimizer.step()
    assert amplitude.item() == pytest.approx(0.6, abs=0.02)


def test_shape_contract_fails_with_assertion():
    projector, volume, base, intrinsics = scene()
    with pytest.raises(AssertionError):
        projector(volume, base[0], intrinsics)


@pytest.mark.parametrize("interpolation", ["nearest", "linear"])
def test_compile_captures_forward_and_backward(interpolation):
    projector, volume, base, intrinsics = scene(interpolation=interpolation)
    compiled = torch.compile(projector, backend="aot_eager", fullgraph=True)
    actual_volume = volume.clone().requires_grad_()
    expected_volume = volume.clone().requires_grad_()
    actual = compiled(actual_volume, base, intrinsics)
    expected = projector(expected_volume, base, intrinsics)
    assert torch.allclose(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    assert torch.allclose(actual_volume.grad, expected_volume.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_matches_cpu_forward_and_backward():
    projector, volume, base, intrinsics = scene()
    volume.requires_grad_()
    pose = CameraPose(base)
    expected = projector(volume, pose(), intrinsics)
    gradients = torch.autograd.grad(
        expected.sum(), (volume, pose.rotation, pose.translation)
    )
    volume_gpu = volume.detach().cuda().requires_grad_()
    pose_gpu = CameraPose(base.cuda())
    actual = projector.cuda()(volume_gpu, pose_gpu(), intrinsics.cuda())
    gradients_gpu = torch.autograd.grad(
        actual.sum(), (volume_gpu, pose_gpu.rotation, pose_gpu.translation)
    )
    assert torch.allclose(actual.cpu(), expected, atol=1e-8)
    for cpu, gpu in zip(gradients, gradients_gpu, strict=True):
        assert torch.allclose(cpu, gpu.cpu(), atol=1e-7)


def test_nearest_gather_voxel_selection_and_clamped_boundaries():
    projector, _, _, _ = scene(interpolation="nearest")
    volume = torch.arange(5 * 6 * 7, dtype=torch.float64).reshape(1, 1, 5, 6, 7)
    points = torch.tensor(
        [
            [
                [
                    [-1.0, 0.0, 0.0],
                    [0.49, 0.0, 0.0],
                    [0.5, 0.0, 0.0],
                    [7.0, 0.0, 0.0],
                    [2.0, 3.0, 4.0],
                ]
            ]
        ],
        dtype=volume.dtype,
    )
    sampled = projector._gather_nearest(volume, points)
    expected = torch.tensor(
        [[[[0.0, 0.0, 1.0, 6.0, (4 * 6 + 3) * 7 + 2]]]], dtype=volume.dtype
    )
    assert torch.equal(sampled, expected)


def test_nearest_volume_gradient_matches_finite_difference():
    projector, volume, base, intrinsics = scene(interpolation="nearest")
    volume.requires_grad_()
    assert torch.autograd.gradcheck(
        lambda values: projector(values, base, intrinsics), (volume,), fast_mode=True
    )


def test_nearest_pose_gradient_and_finite_pose_changes_are_different():
    projector, volume, base, intrinsics = scene(interpolation="nearest")
    pose = CameraPose(base)
    volume.requires_grad_()
    with torch.no_grad():
        pose.translation[:, 0] = 0.4
    predicted = projector(volume, pose(), intrinsics)
    predicted.square().sum().backward()
    assert volume.grad.norm() > 0
    # Integer gather selects CT values but does not differentiate its indices.
    assert pose.rotation.grad is None
    assert pose.translation.grad is None
    pose_only = projector(volume.detach(), pose(), intrinsics)
    assert not pose_only.requires_grad

    with torch.no_grad():
        baseline = projector(volume, pose(), intrinsics)
        pose.translation[:, 0] += 1e-8
        tiny_shift = projector(volume, pose(), intrinsics)
        pose.translation[:, 0] += 0.25
        visible_shift = projector(volume, pose(), intrinsics)
    assert torch.equal(baseline, tiny_shift)
    assert not torch.equal(baseline, visible_shift)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("step_mm", [0.5, 0.1])
@pytest.mark.parametrize("polychromatic", [False, True])
def test_nearest_matches_unchanged_cuda_projector(step_mm, polychromatic):
    from types import SimpleNamespace
    import cupy as cp
    import numpy as np
    from simcbctgenerator.projector import CBCT, Volume, geo
    from simcbctgenerator.projector.legacy import Projector

    shape = (9, 11, 13)
    z, y, x = np.indices(shape)
    mu = (0.002 * (1 + x / 10 + y / 15 + z / 20)).astype(np.float32)
    spacing = np.array([1.2, 1.4, 2.5], dtype=np.float32)
    origin = np.array([10.0, -20.0, 30.0], dtype=np.float32)
    angle = 0.4
    direction = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )
    affine = np.eye(4, dtype=np.float32)
    affine[:3, :3] = direction @ np.diag(spacing)
    affine[:3, 3] = origin
    centre = affine[:3, :3] @ ((np.array(shape[::-1]) - 1) / 2) + origin
    camera = CBCT(
        isocenter=geo.point(*centre),
        alpha=23,
        beta=7,
        gamma=11,
        sensor_height=7,
        sensor_width=9,
        pixel_size=2,
        source_to_detector_distance=60,
        source_to_isocenter_vertical_distance=40,
        detector_offset_x=1,
        detector_offset_y=-2,
    ).get_camera_projection()
    legacy_volume = Volume(
        mu.transpose(2, 1, 0), anatomical_from_IJK=geo.FrameTransform(affine)
    )
    spectral_data = (
        SimpleNamespace(
            spectrum=np.array([0.25, 0.5, 0.25], dtype=np.float32),
            ratio_water=np.array([1.5, 1, 0.8], dtype=np.float32),
            ratio_bone=np.array([2.5, 1, 0.7], dtype=np.float32),
            num_bins=3,
            ref_energy_kev=60,
            mu_ref_water=0.2,
        )
        if polychromatic
        else None
    )
    with Projector(
        legacy_volume,
        camera_intrinsics=camera.intrinsic,
        step=step_mm,
        source_to_detector_distance=60,
        spectral_data=spectral_data,
        T1=0.003,
        T2=0.006,
    ) as legacy:
        expected = legacy.project(camera)
    from simcbctgenerator.projector.core import Projector as SimulationProjector

    for torch_device in ("cpu", "cuda"):
        with SimulationProjector(
            legacy_volume,
            camera_intrinsics=camera.intrinsic,
            step=step_mm,
            source_to_detector_distance=60,
            spectral_data=spectral_data,
            T1=0.003,
            T2=0.006,
            torch_device=torch_device,
        ) as simulation:
            actual = simulation.project(camera)
            assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-4
            assert np.max(np.abs(actual - expected)) < 2e-4
            np.testing.assert_allclose(
                simulation.project(camera, camera),
                np.stack((actual, actual)),
                atol=1e-6,
            )
            if torch_device == "cuda":
                simulation.update_volume_textures(cp.zeros_like(cp.asarray(mu)))
                np.testing.assert_allclose(simulation.project(camera), 0, atol=1e-7)
                simulation.update_volume_textures(cp.asarray(mu))
                np.testing.assert_allclose(
                    simulation.project(camera), actual, atol=1e-6
                )
        simulation.initialize()
        np.testing.assert_allclose(simulation.project(camera), actual, atol=1e-6)
        simulation.free()
    if polychromatic:
        return
    reference = torch.tensor(mu, device="cuda")[None, None]
    projector = TorchProjector(
        shape,
        (7, 9),
        spacing_xyz=reference.new_tensor(spacing),
        origin_lps=reference.new_tensor(origin),
        direction_lps=reference.new_tensor(direction),
        step_mm=step_mm,
        max_ray_length_mm=60,
    )
    poses = reference.new_tensor(camera.world_from_camera3d.data)[None]
    intrinsics = reference.new_tensor(camera.intrinsic.data)[None]
    with torch.no_grad():
        actual = projector(reference, poses, intrinsics)[0, 0].cpu().numpy()
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-4
    assert np.max(np.abs(actual - expected)) < 2e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_compiled_simulation_tracks_device_and_volume_updates():
    import cupy as cp
    import numpy as np
    from simcbctgenerator.projector import CBCT, Volume, geo
    from simcbctgenerator.projector.core import Projector
    from simcbctgenerator.projector.legacy import Projector as LegacyProjector

    density = np.linspace(0.001, 0.02, 9 * 11 * 13, dtype=np.float32).reshape(9, 11, 13)
    volume = Volume(density.transpose(2, 1, 0), spacing=(1, 2, 3))
    device = CBCT(
        isocenter=geo.point(6, 10, 12),
        alpha=10,
        beta=90,
        sensor_height=7,
        sensor_width=9,
        pixel_size=2,
        source_to_detector_distance=60,
        source_to_isocenter_vertical_distance=40,
    )
    with Projector(volume, device=device, step=0.5, compile=True) as new:
        with LegacyProjector(volume, device=device, step=0.5) as old:
            initial = new()
            np.testing.assert_allclose(initial, old(), atol=2e-4)
            device.move_to(alpha=45, detector_offset_x=2)
            moved = new()
            assert not np.allclose(initial, moved)
            np.testing.assert_allclose(moved, old(), atol=2e-4)
            update = cp.asarray(density * 0.5)
            new.update_volume_textures(update)
            old.update_volume_textures(update)
            np.testing.assert_allclose(new(), old(), atol=2e-4)
            np.testing.assert_allclose(new(), moved * 0.5, atol=1e-6)
