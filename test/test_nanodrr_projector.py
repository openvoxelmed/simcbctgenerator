"""nanodrr projection against analytic line integrals in the CBCT geometry."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from simcbctgenerator.projector import CBCT, NanoProjector, geo

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

SIGMA, PEAK, CENTRE = 10.0, 0.04, np.array([6.0, -4.0, 5.0])


def blob():
    """Gaussian attenuation blob (ZYX, mm^-1) on a 1 mm grid, and its LPS affine."""
    n = 96
    origin = -(n - 1) / 2
    axis = torch.arange(n, dtype=torch.float64) + origin
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    r2 = (x - CENTRE[0]) ** 2 + (y - CENTRE[1]) ** 2 + (z - CENTRE[2]) ** 2
    volume = (PEAK * torch.exp(-r2 / (2 * SIGMA**2))).float().cuda()
    world_from_ijk = np.eye(4)
    world_from_ijk[:3, 3] = origin
    return volume, world_from_ijk


def camera(alpha):
    return CBCT(
        isocenter=geo.point(0, 0, 0), alpha=alpha, beta=90, sensor_height=48, sensor_width=64,
        pixel_size=2.0, source_to_detector_distance=1000, source_to_isocenter_vertical_distance=600,
        detector_offset_x=20.0, rotate_camera_left=False,
    ).get_camera_projection()


def analytic(view):
    """Exact line integrals of the blob along the simcbctgenerator rays of ``view``."""
    rows, cols = np.mgrid[: view.sensor_height, : view.sensor_width] + 0.5
    pixels = np.stack([cols, rows, np.ones_like(cols)], -1)
    rays = pixels @ np.asarray(view.world_from_index.data)[:3].T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    offset = CENTRE - view.get_center_in_world()
    distance2 = (offset**2).sum() - (rays @ offset) ** 2
    return PEAK * SIGMA * np.sqrt(2 * np.pi) * np.exp(-distance2 / (2 * SIGMA**2))


@pytest.mark.parametrize("alpha", [0, 75])
def test_line_integrals_match_the_analytic_blob(alpha):
    volume, world_from_ijk = blob()
    view = camera(alpha)
    projection = NanoProjector(volume, world_from_ijk, sdd=1000).project(view).cpu().numpy()
    expected = analytic(view)
    assert expected.max() > 0.5 * PEAK * SIGMA * np.sqrt(2 * np.pi)  # the blob is in view
    np.testing.assert_allclose(projection, expected, atol=3e-3 * expected.max())  # trilinear error on the 1 mm grid


def test_polychromatic_with_unit_ratios_is_monochromatic():
    volume, world_from_ijk = blob()
    view = camera(30)
    spectrum = SimpleNamespace(spectrum=[0.3, 0.7], ratio_water=[1.0, 1.0], ratio_bone=[1.0, 1.0])
    mono = NanoProjector(volume, world_from_ijk, sdd=1000).project(view)
    poly = NanoProjector(volume, world_from_ijk, sdd=1000, spectral_data=spectrum, T1=0.01, T2=0.03).project(view)
    torch.testing.assert_close(poly, mono, rtol=1e-4, atol=1e-5)


def test_update_volume_renders_the_new_volume():
    volume, world_from_ijk = blob()
    view = camera(0)
    projector = NanoProjector(volume, world_from_ijk, sdd=1000)
    first = projector.project(view)
    projector.update_volume(2 * volume)
    torch.testing.assert_close(projector.project(view), 2 * first)


def test_bowtie_spectrum_is_unchanged_on_axis_and_harder_off_axis():
    from simcbctgenerator.utils.physics_config import bowtie_spectrum, generate_spectral_data

    spectral = generate_spectral_data(kvp=120.0)
    profile = torch.tensor([[1.0, 0.8, 0.3]], device="cuda")
    weights = bowtie_spectrum(spectral, profile)
    energies = torch.tensor(spectral.energies_kev, device="cuda")[:, None, None]
    torch.testing.assert_close(weights.sum(0), torch.ones_like(profile))
    torch.testing.assert_close(weights[:, 0, 0], torch.tensor(spectral.spectrum, device="cuda"), atol=1e-6, rtol=1e-4)
    mean = (weights * energies).sum(0)[0]
    assert mean[0] < mean[1] < mean[2]


def test_pixel_spectrum_reduces_to_the_global_spectrum():
    volume, world_from_ijk = blob()
    view = camera(30)
    spectrum = SimpleNamespace(spectrum=[0.3, 0.7], ratio_water=[1.4, 0.9], ratio_bone=[2.0, 0.8])
    pixel = torch.tensor([0.3, 0.7], device="cuda")[:, None, None].expand(2, view.sensor_height, view.sensor_width)
    kwargs = dict(sdd=1000, spectral_data=spectrum, T1=0.01, T2=0.03)
    torch.testing.assert_close(NanoProjector(volume, world_from_ijk, pixel_spectrum=pixel, **kwargs).project(view),
                               NanoProjector(volume, world_from_ijk, **kwargs).project(view))


def test_physical_beam_matches_the_central_spectrum_and_hardens_off_axis():
    from simcbctgenerator.acquisition import BeamProfile
    from simcbctgenerator.beam import column_beam
    from simcbctgenerator.utils.config import CBCTSystemConfig, Vendor
    from simcbctgenerator.utils.physics_config import ELEKTA_XVI_PHYSICAL_BEAM, cached_spectral_data

    config = (CBCTSystemConfig.for_vendor(Vendor.ELEKTA).with_geometry(detector_pixels_h=64, detector_pixels_w=128)
              .with_physics(**ELEKTA_XVI_PHYSICAL_BEAM, polychromatic=True))
    beam = BeamProfile.from_system_config(config)
    profile = beam()[0].numpy() / beam()[0].numpy().max()
    spectral = cached_spectral_data(config)
    _, weights = column_beam(config, beam.x_mm.numpy(), spectral.energies_kev)
    energies = np.array(spectral.energies_kev)
    np.testing.assert_allclose(weights.sum(1), 1.0, rtol=1e-6)
    central = np.argmin(np.abs(beam.x_mm.numpy()))
    assert abs((weights[central] * energies).sum() - (np.array(spectral.spectrum) * energies).sum()) < 0.3
    assert (weights[0] * energies).sum() > (weights[central] * energies).sum() + 5  # bowtie hardens the far edge
    assert 0.10 < profile[0] < 0.15 and profile.max() == 1.0  # measured F1 flood: 0.124 at the far edge
