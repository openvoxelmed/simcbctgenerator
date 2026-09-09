"""Native binding parity and texture lifetime using the included thorax CT."""

from pathlib import Path
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest
import SimpleITK as sitk
import torch

from simcbctgenerator.projector import CBCT, Volume, geo
from simcbctgenerator.projector.legacy import Projector as LegacyProjector
from simcbctgenerator.projector.torch_cuda import CudaProjector, prepare_geometry

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def scene():
    ct = sitk.ReadImage(
        str(Path(__file__).parent / "test_data/thorax/ct.mha"), sitk.sitkFloat32
    )
    ct = sitk.Shrink(ct, [3, 3, 1])
    mu = np.maximum((sitk.GetArrayFromImage(ct) + 1000) / 53220, 0)
    affine = np.eye(4)
    affine[:3, :3] = np.array(ct.GetDirection()).reshape(3, 3) @ np.diag(
        ct.GetSpacing()
    )
    affine[:3, 3] = ct.GetOrigin()
    volume = Volume(
        mu.transpose(2, 1, 0), anatomical_from_IJK=geo.FrameTransform(affine)
    )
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


def test_forward_only_contract(scene):
    volume, tensor, device = scene
    with pytest.raises(AssertionError):
        CudaProjector(tensor.detach().requires_grad_())
    native = CudaProjector(tensor)
    geometry = prepare_geometry(
        volume, device.get_camera_projection(), device=tensor.device
    )
    with pytest.raises(RuntimeError, match="forward only"):
        native.project(geometry.requires_grad_(), (32, 40))
    with pytest.raises(RuntimeError, match="contiguous CUDA float32"):
        native.update_volume(tensor.double())
