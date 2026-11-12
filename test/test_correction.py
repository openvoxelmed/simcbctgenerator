"""Projection pre-corrections: scatter subtraction, water beam-hardening, and the DRRGenerator options."""

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from simcbctgenerator.acquisition import UINT16_CEILING, BeamProfile, SharedAcquisition, to_uint16
from simcbctgenerator.beam import column_beam
from simcbctgenerator.correction import (
    correct_water,
    gaussian_lowpass,
    scatter_estimate,
    subtract_scatter,
    water_correction_coefficients,
    water_line_integrals,
)
from simcbctgenerator.generate_projections import DRRGenerator
from simcbctgenerator.utils.config import CBCTSystemConfig, Vendor
from simcbctgenerator.utils.physics_config import ELEKTA_XVI_PHYSICAL_BEAM, generate_spectral_data

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def acquisition():
    beam = BeamProfile.legacy(rows=48, columns=64, pixel_size_mm=2, offset_mm=-20, amplitude=1.07, std=80)
    return SharedAcquisition(beam, 1e6, spr=1.6)


def phantom_line_integrals(rows=48, columns=64):
    v, u = torch.meshgrid(torch.linspace(-1, 1, rows), torch.linspace(-1, 1, columns), indexing="ij")
    return (4.0 * (1 - u.square() - 0.5 * v.square()).clamp_min(0).sqrt()).double()


def smooth_scatter(rows=48, columns=64):
    v, u = torch.meshgrid(torch.linspace(-1, 1, rows), torch.linspace(-1, 1, columns), indexing="ij")
    return (2e4 * torch.exp(-(u.square() + v.square()) / 0.8)).double()


def test_lowpass_keeps_constants_and_the_mean():
    image = torch.full((20, 30), 3.0, dtype=torch.float64)
    torch.testing.assert_close(gaussian_lowpass(image, 7.0), image)
    spike = torch.zeros(41, 41, dtype=torch.float64)
    spike[20, 20] = 1.0
    blurred = gaussian_lowpass(spike, 3.0)
    assert blurred.sum().item() == pytest.approx(1.0, abs=1e-9) and blurred[20, 20] < 0.02
    assert gaussian_lowpass(image, 0.0) is image


def test_scatter_subtraction_recovers_the_primary():
    model, lines, scatter = acquisition(), phantom_line_integrals(), smooth_scatter()
    measured = model.detector_values(lines, noise=False, scatter=scatter)
    primary = model.detector_values(lines, noise=False, scatter=torch.zeros_like(scatter))
    units = model.open_beam_value() / model.incident()
    exact = subtract_scatter(measured, scatter * units, floor=0.0)
    assert (exact - primary).abs().max() <= 1  # uint16 rounding only
    # A heavily low-passed, scaled estimate of a smooth map leaves a smooth residual of about 1 - fraction.
    estimate = scatter_estimate(scatter, fraction=0.9, sigma_px=4.0) * units
    corrected = subtract_scatter(measured, estimate, floor=0.0)
    true = scatter * units
    inside = true > 0.5 * true.max()
    assert ((corrected - primary)[inside] / true[inside]).mean().item() == pytest.approx(0.1, abs=0.03)
    assert ((corrected - primary).abs() <= (measured - primary).abs()).all()


def test_scatter_subtraction_keeps_counts_positive_and_censored_pixels():
    values = torch.tensor([[100.0, 1000.0, float(UINT16_CEILING)]])
    corrected = subtract_scatter(values, torch.tensor([[500.0, 500.0, 500.0]]), floor=0.05)
    assert corrected.tolist() == [[5.0, 500.0, float(UINT16_CEILING)]]


def test_flat_scatter_is_recovered_through_the_acquisition_model():
    model, lines = acquisition(), phantom_line_integrals()
    measured = model.detector_values(lines, noise=False)
    _, primary_counts, scatter = model.components(lines)
    units = model.open_beam_value() / model.incident()
    corrected = subtract_scatter(measured, scatter_estimate(scatter, fraction=1.0, sigma_px=10.0) * units, floor=0.0)
    expected = to_uint16(primary_counts, model.photons_per_unit())
    assert (corrected - expected).abs().max() <= 1


@pytest.fixture(scope="module")
def spectral():
    return generate_spectral_data(kvp=120.0, detector="energy_integrating", csi_mm=0.8)


def water_frames(weights, ratio, thickness_mm, mu_ref_mm):
    reference = mu_ref_mm * thickness_mm
    poly = water_line_integrals(weights, ratio, reference)
    return reference, torch.as_tensor(UINT16_CEILING * np.exp(-poly)).round()


def test_water_correction_linearises_a_water_cylinder(spectral):
    # Chords of a 300 mm water cylinder: thickness 0 to 300 mm across the detector row.
    thickness = 300 * np.sqrt(np.clip(1 - np.linspace(-1, 1, 201) ** 2, 0, None))
    mu = spectral.mu_ref_water / 10
    reference, frame = water_frames(spectral.spectrum, spectral.ratio_water, thickness, mu)
    coefficients = water_correction_coefficients(spectral.spectrum, spectral.ratio_water,
                                                 max_line_integral=float(np.log(UINT16_CEILING)))
    corrected = correct_water(frame[None], UINT16_CEILING, torch.as_tensor(np.repeat(coefficients, 201, 1)))[0]
    before = -np.log(frame.clamp_min(1).numpy() / UINT16_CEILING)
    after = -np.log(corrected.clamp_min(1).numpy() / UINT16_CEILING)
    # Line integrals proportional to thickness: water reconstructs to one value, 0 HU.
    assert np.abs(before - reference).max() > 0.05
    assert np.abs(after - reference).max() < 0.01
    slope = np.polyfit(thickness, after, 1)[0]
    assert slope == pytest.approx(mu, rel=2e-3)


def test_water_correction_fits_every_column_of_the_physical_beam(spectral):
    config = CBCTSystemConfig.for_vendor(Vendor.ELEKTA).with_physics(**ELEKTA_XVI_PHYSICAL_BEAM, polychromatic=True)
    x_mm = np.linspace(-320, 90, 5)
    _, weights = column_beam(config, x_mm, spectral.energies_kev)
    coefficients = water_correction_coefficients(weights.T, spectral.ratio_water, max_line_integral=11.0)
    assert coefficients.shape == (6, 5)
    thickness = np.linspace(0, 280, 15)
    reference = spectral.mu_ref_water / 10 * thickness
    poly = water_line_integrals(weights.T, spectral.ratio_water, reference)  # (columns, thickness)
    for column in range(5):
        assert np.abs(np.polyval(coefficients[:, column], poly[column]) - reference).max() < 1e-3
    # The bowtie hardens the edge columns: the corrections differ across the panel.
    assert not np.allclose(coefficients[:, 0], coefficients[:, 2], rtol=1e-2)


def cylinder_patient(n=48, spacing=4.0):
    distance = np.add.outer(np.zeros(n), np.add.outer((np.arange(n) - (n - 1) / 2) ** 2,
                                                       (np.arange(n) - (n - 1) / 2) ** 2))
    image = sitk.GetImageFromArray(np.where(distance < 20**2, 0.0, -1000.0).astype(np.float32))
    image.SetSpacing([spacing] * 3)
    image.SetOrigin([-(n - 1) / 2 * spacing] * 3)
    return type("Patient", (), dict(ct_image=image, ct_array=sitk.GetArrayFromImage(image), iso_center=np.zeros(3)))


def frames(tmp_path, config, seed=3, **kwargs):
    generator = DRRGenerator(output_dir=tmp_path, system_config=config)
    image = generator.generate_all_projections(cylinder_patient(), return_projections=True, save_individual=False,
                                               generator=torch.Generator("cuda").manual_seed(seed), **kwargs)
    return generator, sitk.GetArrayFromImage(image)


def config(**physics):
    return (CBCTSystemConfig.for_vendor(Vendor.ELEKTA)
            .with_geometry(angle_increments=90.0, detector_pixels_h=96, detector_pixels_w=96)
            .with_physics(**physics))


@cuda
@pytest.mark.parametrize("physics", [{}, dict(polychromatic=True, T1=-200.0, T2=400.0)])
def test_options_off_leave_the_frames_unchanged(tmp_path, physics):
    generator, stored = frames(tmp_path, config(**physics))
    # Frames as written before the corrections existed: noise and scatter only.
    rng = torch.Generator("cuda").manual_seed(3)
    expected = []
    for angle in generator.system_config.effective_angles:
        with torch.no_grad():
            frame = generator.add_noise_and_scatter(generator.create_projections(angle), generator=rng)
        expected.append(frame.cpu().numpy().astype(np.uint16))
    assert stored.dtype == np.uint16 and np.array_equal(stored, np.array(expected))


@cuda
def test_options_on_raise_the_corrected_signal(tmp_path):
    poly = dict(polychromatic=True, T1=-200.0, T2=400.0, no_noise=True)
    _, plain = frames(tmp_path / "plain", config(**poly))
    _, scatter = frames(tmp_path / "scatter", config(**poly, scatter_correction=True))
    _, both = frames(tmp_path / "both", config(**poly, scatter_correction=True, water_correction=True))
    shadow = plain < 0.5 * UINT16_CEILING
    # Less signal after scatter subtraction, still positive; the water correction then changes it.
    assert (scatter[shadow] < plain[shadow]).mean() > 0.95 and scatter[shadow].min() > 0
    assert (both[shadow] != scatter[shadow]).mean() > 0.9 and np.array_equal(both[~shadow] > 0, scatter[~shadow] > 0)


@cuda
def test_water_correction_is_ignored_for_monochromatic_projection(tmp_path, caplog):
    _, plain = frames(tmp_path / "plain", config(no_noise=True))
    _, water = frames(tmp_path / "water", config(no_noise=True, water_correction=True))
    assert np.array_equal(plain, water) and "water_correction" in caplog.text
