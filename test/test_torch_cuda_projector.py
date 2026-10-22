"""Native binding parity and texture lifetime using the included thorax CT."""

from pathlib import Path
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest
import SimpleITK as sitk
import torch

from simcbctgenerator.projector import CBCT, Volume, attenuation_from_hu, geo
from simcbctgenerator.projector.legacy import Projector as LegacyProjector
from simcbctgenerator.projector.torch_cuda import CudaProjector, prepare_geometry

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def scene():
    ct = sitk.ReadImage(
        str(Path(__file__).parent / "test_data/thorax/ct.mha"), sitk.sitkFloat32
    )
    ct = sitk.Shrink(ct, [3, 3, 1])
    mu = attenuation_from_hu(sitk.GetArrayFromImage(ct))
    volume = Volume.from_sitk(ct, mu)
    centre = ct.TransformContinuousIndexToPhysicalPoint(
        [(n - 1) / 2 for n in ct.GetSize()]
    )
    device = CBCT(
        isocenter=geo.point(*centre),
        alpha=37,
        beta=7,
        gamma=3,
        sensor_height=32,
        sensor_width=40,
        pixel_size=20,
        source_to_detector_distance=1000,
        source_to_isocenter_vertical_distance=650,
        detector_offset_x=17,
        detector_offset_y=-11,
        rotate_camera_left=False,
    )
    return volume, torch.tensor(mu, device="cuda"), device


@pytest.mark.parametrize("step", [1.0, 0.5, 0.1])
@pytest.mark.parametrize("spectral", [False, True])
def test_native_forward_is_bitwise_identical(scene, step, spectral):
    volume, tensor, device = scene
    camera = device.get_camera_projection()
    sd = (
        SimpleNamespace(
            spectrum=[0.25, 0.5, 0.25],
            ratio_water=[1.5, 1, 0.8],
            ratio_bone=[2.5, 1, 0.7],
            num_bins=3,
            ref_energy_kev=60,
            mu_ref_water=0.2,
        )
        if spectral
        else None
    )
    native = CudaProjector(tensor, step=step, spectral_data=sd, T1=0.015, T2=0.025)
    geometry = prepare_geometry(volume, camera, device=tensor.device)
    with LegacyProjector(
        volume,
        camera_intrinsics=camera.intrinsic,
        step=step,
        source_to_detector_distance=1000,
        spectral_data=sd,
        T1=0.015,
        T2=0.025,
    ) as legacy:
        expected = legacy.project(camera)
        np.testing.assert_array_equal(
            native.project(geometry, (32, 40)).cpu().numpy(), expected
        )
        changed = tensor.flip(2).contiguous()
        native.update_volume(changed)
        legacy.update_volume_textures(cp.from_dlpack(changed))
        np.testing.assert_array_equal(
            native.project(geometry, (32, 40)).cpu().numpy(), legacy.project(camera)
        )
        native.update_volume(tensor)
        np.testing.assert_array_equal(
            native.project(geometry, (32, 40)).cpu().numpy(), expected
        )


def test_stream_order_and_destruction(scene):
    volume, tensor, device = scene
    geometry = prepare_geometry(
        volume, device.get_camera_projection(), device=tensor.device
    )
    native = CudaProjector(tensor)
    expected = native.project(geometry, (32, 40)).clone()
    zero = torch.zeros_like(tensor)
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    first.wait_stream(torch.cuda.current_stream())
    second.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(first):
        native.update_volume(zero)
    with torch.cuda.stream(second):
        empty = native.project(geometry, (32, 40))
        native.update_volume(tensor)
    with torch.cuda.stream(first):
        restored = native.project(geometry, (32, 40))
    # Destruction waits for texture users; returned tensors remain valid.
    del native
    torch.testing.assert_close(empty, torch.zeros_like(empty), rtol=0, atol=0)
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)


def test_gradient_contract(scene):
    volume, tensor, device = scene
    native = CudaProjector(tensor.detach().requires_grad_())
    geometry = prepare_geometry(
        volume, device.get_camera_projection(), device=tensor.device
    )
    with pytest.raises(AssertionError, match="Camera gradients require explicit"):
        native.project(geometry.requires_grad_(), (32, 40))
    with pytest.raises(RuntimeError, match="contiguous CUDA float32"):
        native.update_volume(tensor.double())


@pytest.mark.parametrize("step", [1.0, 0.1])
def test_ct_adjoint_matches_forward_directional_derivative(scene, step):
    volume, tensor, device = scene
    geometry = prepare_geometry(
        volume, device.get_camera_projection(), device=tensor.device
    )
    reference = tensor.detach().clone().requires_grad_()
    native = CudaProjector(reference, step=step)
    generator = torch.Generator(device="cuda").manual_seed(9)
    upstream = torch.randn((32, 40), device="cuda", generator=generator)
    output = native.project(geometry, (32, 40))
    (output * upstream).sum().backward()
    direction = torch.randn(tensor.shape, device="cuda", generator=generator)
    native.update_volume(direction)
    expected = (native.project(geometry, (32, 40)) * upstream).sum()
    actual = (reference.grad * direction).sum()
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=0.02)
    assert reference.grad.abs().sum() > 0


def test_spectral_ct_gradient_matches_finite_difference(scene):
    volume, tensor, device = scene
    geometry = prepare_geometry(
        volume, device.get_camera_projection(), device=tensor.device
    )
    # Stay away from the clamp and fuzzy-material threshold discontinuities.
    reference = (0.02 + tensor * 0.2).detach().requires_grad_()
    sd = SimpleNamespace(
        spectrum=[0.25, 0.5, 0.25], ratio_water=[1.5, 1, 0.8], ratio_bone=[2.5, 1, 0.7]
    )
    native = CudaProjector(reference, step=0.5, spectral_data=sd, T1=0.015, T2=0.04)
    native.project(geometry, (32, 40)).mean().backward()
    direction = (
        torch.sin(
            torch.arange(tensor.numel(), device="cuda").reshape(tensor.shape) * 0.001
        )
        * 0.002
    )
    epsilon = 0.1
    with torch.no_grad():
        native.update_volume(reference + epsilon * direction)
        upper = native.project(geometry, (32, 40)).mean()
        native.update_volume(reference - epsilon * direction)
        lower = native.project(geometry, (32, 40)).mean()
    expected = (upper - lower) / (2 * epsilon)
    actual = (reference.grad * direction).sum()
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=2e-5)


def test_saved_ct_survives_later_texture_updates(scene):
    volume, tensor, device = scene
    geometry = prepare_geometry(
        volume, device.get_camera_projection(), device=tensor.device
    )
    first = tensor.detach().clone().requires_grad_()
    native = CudaProjector(first, pose_gradient="trilinear", step=1)
    camera_a = geometry.detach().clone().requires_grad_()
    first_loss = native.project(camera_a, (32, 40)).sum()
    second = (tensor.flip(2) * 0.5).detach().requires_grad_()
    native.update_volume(second)
    camera_b = geometry.detach().clone().requires_grad_()
    second_loss = native.project(camera_b, (32, 40)).sum()
    native.step = 0.5  # Backward must use each forward call's saved settings.
    (first_loss + second_loss).backward()
    baseline = CudaProjector(first.detach(), pose_gradient="trilinear", step=1)
    camera_ref = geometry.detach().clone().requires_grad_()
    baseline.project(camera_ref, (32, 40)).sum().backward()
    torch.testing.assert_close(camera_a.grad, camera_ref.grad, rtol=1e-4, atol=0.02)
    assert not torch.allclose(camera_a.grad, camera_b.grad)
    assert first.grad is not None and second.grad is not None


@pytest.mark.parametrize("use_ramp", [False, True])
def test_camera_surrogate_matches_linear_reference(scene, use_ramp):
    from simcbctgenerator.projector import CameraPose, TorchProjector
    from simcbctgenerator.projector.torch_cuda import prepare_differentiable_geometry

    volume, tensor, device = scene
    if use_ramp:
        z, y, x = torch.meshgrid(
            *(torch.arange(n, device="cuda") for n in tensor.shape), indexing="ij"
        )
        tensor = (0.002 + 0.0001 * x + 0.00003 * y + 0.0002 * z).float()
    camera = device.get_camera_projection()
    pose = CameraPose(
        torch.tensor(
            camera.world_from_camera3d.data, device="cuda", dtype=torch.float64
        )[None]
    )
    with torch.no_grad():
        pose.rotation[:] = pose.rotation.new_tensor([0.002, -0.003, 0.001])
        pose.translation[:] = pose.translation.new_tensor([0.3, -0.2, 0.1])
    intrinsics = pose.base.new_tensor(camera.intrinsic.data)
    native = CudaProjector(tensor, step=1, pose_gradient="trilinear")
    geometry = prepare_differentiable_geometry(volume, pose()[0], intrinsics)
    torch.manual_seed(9)
    upstream = torch.randn((32, 40), device="cuda", dtype=torch.float64)
    affine = pose.base.new_tensor(volume.world_from_ijk.data)
    spacing = torch.linalg.vector_norm(affine[:3, :3], dim=0)
    reference = TorchProjector(
        tuple(tensor.shape),
        (32, 40),
        spacing_xyz=spacing,
        origin_lps=affine[:3, 3],
        direction_lps=affine[:3, :3] / spacing,
        step_mm=1,
        max_ray_length_mm=1000,
        interpolation="linear",
        ray_chunk_size=128,
    )
    if not use_ramp:
        # Trilinear derivatives jump at voxel centres. Exclude rays whose
        # samples lie within 0.001 voxels of a knot: float32 CUDA and float64
        # reference arithmetic may otherwise choose opposite one-sided slopes.
        with torch.no_grad():
            source, rays = reference._rays(pose(), intrinsics[None])
            source_index = (source - reference.origin_lps) @ reference.world_to_index.T
            directions = rays @ reference.world_to_index.T
            entry, length = reference._ray_bounds(source_index, directions)
            samples = reference.sample_number
            index = (
                source_index[:, None, None]
                + (entry[..., None] + samples)[..., None] * directions[:, :, None]
            )
            active = samples < torch.ceil(length[..., None])
            near_knot = ((index - index.round()).abs() < 0.001).any(-1) & active
            stable = ~near_knot.any(-1).reshape(32, 40)
            upstream *= stable
            assert (stable & (length.reshape(32, 40) > 0)).sum() > 100
    (native.project(geometry, (32, 40)) * upstream).sum().backward()
    actual = torch.cat((pose.rotation.grad.flatten(), pose.translation.grad.flatten()))
    pose.zero_grad()
    (
        reference(tensor.double()[None, None], pose(), intrinsics[None])[0, 0]
        * upstream
    ).sum().backward()
    expected = torch.cat(
        (pose.rotation.grad.flatten(), pose.translation.grad.flatten())
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_enabling_backward_keeps_forward_bitwise_equal(scene):
    volume, tensor, device = scene
    native = CudaProjector(tensor.detach().requires_grad_(), pose_gradient="trilinear")
    geometry = prepare_geometry(
        volume, device.get_camera_projection(), device=tensor.device
    ).requires_grad_()
    differentiable = native.project(geometry, (32, 40))
    with torch.no_grad():
        inference = native.project(geometry, (32, 40))
    assert differentiable.requires_grad
    assert torch.equal(differentiable, inference)


def test_spectral_transmission_clamp_has_zero_gradient(scene):
    volume, tensor, device = scene
    saturated = torch.full_like(tensor, 1000, requires_grad=True)
    sd = SimpleNamespace(spectrum=[1.0], ratio_water=[1.0], ratio_bone=[1.0])
    native = CudaProjector(saturated, step=1, spectral_data=sd)
    geometry = prepare_geometry(
        volume, device.get_camera_projection(), device=tensor.device
    )
    native.project(geometry, (32, 40)).sum().backward()
    assert torch.count_nonzero(saturated.grad) == 0


def test_inplace_ct_edit_requires_texture_update(scene):
    volume, tensor, device = scene
    reference = tensor.detach().clone().requires_grad_()
    native = CudaProjector(reference)
    geometry = prepare_geometry(
        volume, device.get_camera_projection(), device=tensor.device
    )
    with torch.no_grad():
        reference.mul_(0.5)
    with pytest.raises(AssertionError, match="update_volume"):
        native.project(geometry, (32, 40))
    native.update_volume(reference)
    assert torch.isfinite(native.project(geometry, (32, 40))).all()


def test_drr_generator_matches_legacy_projector():
    from simcbctgenerator.generate_projections import DRRGenerator

    ct = sitk.Shrink(
        sitk.ReadImage(
            str(Path(__file__).parent / "test_data/thorax/ct.mha"), sitk.sitkFloat32
        ),
        [3, 3, 1],
    )
    centre = ct.TransformContinuousIndexToPhysicalPoint(
        [(n - 1) / 2 for n in ct.GetSize()]
    )
    patient = SimpleNamespace(
        ct_image=ct, ct_array=sitk.GetArrayFromImage(ct), iso_center=np.array(centre)
    )
    g = DRRGenerator.__new__(DRRGenerator)
    g.system_config = SimpleNamespace(
        physics=SimpleNamespace(threads=16, T1=0.0, T2=0.0, filtration_material="al"),
        effective_source_detector_distance=1536.0,
        effective_source_origin_distance=1000.0,
        pixel_size=(8.0, 8.0),
        geometry=SimpleNamespace(
            detector_pixels_h=32, detector_pixels_w=40, detector_offset=11.0
        ),
        has_xml_geometry=False,
    )
    g.acquisition = torch.nn.Module()
    g.spectral_data = g.projector = g.lps_from_ijk = None
    g.convert_patient_volume(patient)
    g.set_projector(patient.iso_center)
    # Torch and NumPy float32 division may round HU -> mu one ulp apart.
    np.testing.assert_allclose(
        g.density.cpu().numpy(),
        np.maximum((patient.ct_array + 1000) / 53220, 0.0),
        rtol=1e-6,
        atol=0,
    )
    reference = Volume(
        data=g.density.cpu().numpy().transpose(2, 1, 0),
        anatomical_from_IJK=g.lps_from_ijk,
    )
    # nanodrr samples trilinearly and the legacy projector nearest-neighbour, so
    # they agree to the interpolation-model difference (about 1 % on this coarse CT).
    def relative_l2(actual, expected):
        return np.linalg.norm(actual - expected) / np.linalg.norm(expected)

    with LegacyProjector(reference, device=g.cbct, threads=16) as legacy:
        for angle in (0.0, 73.0, 181.0):
            actual = g.create_projections(angle)
            assert actual.is_cuda
            assert relative_l2(actual.cpu().numpy(), legacy.project()) < 0.03
        # 4D motion hands the generator a new volume for every view.
        moved = cp.from_dlpack(g.density.flip(0).contiguous())
        g.projector.update_volume(torch.from_dlpack(moved))
        legacy.update_volume_textures(moved)
        assert relative_l2(g.create_projections(90.0).cpu().numpy(), legacy.project()) < 0.03


def test_inference_mode_forward(scene):
    volume, tensor, device = scene
    with torch.inference_mode():
        native = CudaProjector(tensor.clone())
        geometry = prepare_geometry(
            volume, device.get_camera_projection(), device=tensor.device
        )
        output = native.project(geometry, (32, 40))
        assert torch.isfinite(output).all()
        assert not output.requires_grad
