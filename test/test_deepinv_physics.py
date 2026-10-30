"""MotionCBCT: exact adjoint, coarse level consistent with the fine one, detector mask."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("deepinv")
from simcbctgenerator.projector import CBCT, NanoProjector, geo  # noqa: E402
from simcbctgenerator.projector.deepinv_physics import MotionCBCT, bin_projections  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

N = 32  # volume edge, 1 mm voxels centred on the isocenter


def operator(**kwargs):
    world_from_ijk = np.eye(4)
    world_from_ijk[:3, 3] = -(N - 1) / 2
    projector = NanoProjector(torch.zeros(N, N, N, device="cuda"), world_from_ijk, sdd=1000, n_samples=200)
    cameras = [
        CBCT(isocenter=geo.point(0, 0, 0), alpha=alpha, beta=90, sensor_height=32, sensor_width=32,
             pixel_size=2.0, source_to_detector_distance=1000, source_to_isocenter_vertical_distance=600,
             rotate_camera_left=False).get_camera_projection()
        for alpha in (0, 60, 120, 180)
    ]
    return MotionCBCT(projector, cameras, (N, N, N), **kwargs)


def shift(t):
    """Pull field moving everything by ``2 t`` mm along x."""
    field = torch.zeros(N, N, N, 3, device="cuda")
    field[..., 0] = 2.0 * t
    return field


def blob():
    axis = torch.arange(N, dtype=torch.float32, device="cuda") - (N - 1) / 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    return (0.02 * torch.exp(-(x**2 + (y - 3) ** 2 + z**2) / 50))[None, None]


def test_adjoint_matches_forward_with_motion():
    physics = operator(motion=shift, times=[0.0, 0.0, 1.0, 2.0], spacing=(1.0, 1.0, 1.0))
    torch.manual_seed(0)
    x = torch.rand(1, 1, N, N, N, device="cuda")
    with torch.no_grad():
        ax = physics.A(x)
    y = torch.rand_like(ax)
    lhs, rhs = (ax * y).sum(), (x * physics.A_adjoint(y)).sum()
    torch.testing.assert_close(lhs, rhs, rtol=1e-4, atol=0)


def test_motion_moves_the_projection():
    static = operator()
    moving = operator(motion=shift, times=[1.0] * 4, spacing=(1.0, 1.0, 1.0))
    with torch.no_grad():
        assert (moving.A(blob()) - static.A(blob())).abs().max() > 0.05 * static.A(blob()).max()


def test_coarse_operator_matches_binned_fine_projections():
    fine = operator(motion=shift, times=[0.0, 0.5, 1.0, 1.5], spacing=(1.0, 1.0, 1.0))
    coarse = fine.coarsen((2, 2, 2), 2)
    x = blob()
    with torch.no_grad():
        expected = bin_projections(fine.A(x), 2)
        actual = coarse.A(F.avg_pool3d(x, 2))
    assert actual.shape == expected.shape == (1, 1, 4, 16, 16)
    assert (actual - expected).abs().max() < 0.03 * expected.max()


def test_mask_removes_pixels_and_coarsens_conservatively():
    mask = torch.ones(4, 32, 32, dtype=torch.bool)
    mask[:, 16, 16] = False  # a pixel the blob projects onto
    physics = operator(mask=mask)
    with torch.no_grad():
        y = physics.A(blob())
    assert (y[0, 0, :, 16, 16] == 0).all() and (y[0, 0, :, 16, 17] != 0).all()
    coarse_mask = physics.coarsen((2, 2, 2), 2).mask
    assert not coarse_mask[:, 8, 8].any() and coarse_mask[:, 8, 9].all()
