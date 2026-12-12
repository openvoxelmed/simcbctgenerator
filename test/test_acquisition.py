import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from simcbctgenerator.acquisition import (
    UINT16_CEILING,
    BeamProfile,
    SharedAcquisition,
    from_uint16,
    line_integrals_from_uint16,
    sample_poisson,
    to_uint16,
)


def model(spr=1.6):
    return SharedAcquisition(
        BeamProfile.legacy(
            rows=3, columns=7, pixel_size_mm=2, offset_mm=-4, amplitude=1.07, std=9
        ),
        10000,
        spr=spr,
    )


@pytest.mark.parametrize("kind", ["gaussian", "double_sigmoid"])
def test_profile_matches_numpy_legacy(kind):
    beam = BeamProfile.legacy(
        rows=3,
        columns=23,
        pixel_size_mm=0.8,
        offset_mm=-5,
        amplitude=1.07,
        std=6,
        floor=0.3,
        kind=kind,
        ds_Afloor=0.2,
        ds_edge1=-8,
        ds_slope1=0.3,
        ds_edge2=5,
        ds_slope2=-0.2,
    )
    x = np.linspace(-23 * 0.8 / 2, 23 * 0.8 / 2, 23) - 5
    if kind == "gaussian":
        expected = np.maximum(1.07 * np.exp(-x * x / (2 * 6**2)), 0.3)
    else:
        rise = 1 / (1 + np.exp(-(x + 8) * 0.3))
        second = 1 - 1 / (1 + np.exp(-(x - 5) * -0.2))
        raw = rise * second + 0.2 * (1 - rise)
        expected = 1.07 * raw / raw.max()
    np.testing.assert_allclose(
        beam().numpy(), np.broadcast_to(expected, (3, 23)), rtol=1e-12
    )


@pytest.mark.parametrize("attenuated", [True, False])
def test_flat_scatter_requires_an_attenuating_object(attenuated):
    m = model()
    p = np.linspace(0.8, 4, 21).reshape(3, 7) if attenuated else np.full((3, 7), 0.2)
    i0 = m.incident().numpy()
    primary = np.exp(-p) * i0
    selected = primary[np.exp(-p) < 0.5]
    scatter = 1.6 * (np.percentile(selected, 5) if selected.size else 0.0)
    np.testing.assert_allclose(
        m.mean_counts(torch.from_numpy(p)).numpy(), primary + scatter, rtol=1e-12
    )


def test_uint16_matches_legacy_saturation_clip():
    m = model(spr=0)
    i0 = m.incident()
    counts = i0 * torch.logspace(-2.5, 0.3, 21, dtype=torch.float64).reshape(3, 7)
    legacy = -torch.log((counts.clamp_min(1) / i0 * 2.0).clamp(1e-6, 1))
    values = to_uint16(counts, m.photons_per_unit(2.0))
    torch.testing.assert_close(line_integrals_from_uint16(values), legacy, rtol=0, atol=2e-3)
    censored = counts * 2.0 >= i0
    assert censored.any() and (values[censored] == UINT16_CEILING).all()


def test_from_uint16_keeps_values_and_masks_starved_and_censored():
    values = torch.tensor([0.0, 1.0, 20.0, 65535.0], dtype=torch.float64)
    counts, valid = from_uint16(values, 3.0)
    assert valid.tolist() == [False, True, True, False]
    torch.testing.assert_close(counts, values * 3)


def test_detector_values_noise_gradient_switch():
    m = model(0.3)
    p = torch.linspace(1.0, 4.0, 21, dtype=torch.float64).reshape(3, 7).requires_grad_()
    mean, scale = m.mean_counts(p), m.photons_per_unit(2.0)
    fixed = mean.detach()
    noise = torch.poisson(fixed, generator=torch.Generator().manual_seed(0)) - fixed
    frozen = torch.autograd.grad((mean / scale).sum(), p, retain_graph=True)[0]
    aware = torch.autograd.grad((mean * (1 + noise / (2 * fixed)) / scale).sum(), p)[0]
    for sampled, noise_gradient, expected in (
        (False, True, frozen), (True, False, frozen), (True, True, aware)
    ):
        values = m.detector_values(
            p,
            saturation_factor=2.0,
            noise=sampled,
            noise_gradient=noise_gradient,
            generator=torch.Generator().manual_seed(0),
        )
        assert torch.equal(values, values.round()) and (values < UINT16_CEILING).all()
        torch.testing.assert_close(torch.autograd.grad(values.sum(), p)[0], expected)


def test_scatter_gradient_switch():
    m = model(0.3)
    (spr,) = m.fit_parameters(["log_spr"])
    p = torch.linspace(1.0, 4.0, 21, dtype=torch.float64).reshape(3, 7).requires_grad_()
    primary_only = torch.autograd.grad(m.components(p)[1].sum(), p)[0]
    with_scatter = torch.autograd.grad(m.mean_counts(p).sum(), p)[0]
    detached = m.mean_counts(p, scatter_gradient=False)
    torch.testing.assert_close(detached, m.mean_counts(p))
    assert not torch.allclose(with_scatter, primary_only)
    grad_p, grad_spr = torch.autograd.grad(detached.sum(), [p, spr], allow_unused=True)
    torch.testing.assert_close(grad_p, primary_only)
    assert grad_spr is None


def test_noise_gradient_reduces_poisson_bias():
    lam0, target = 20.0, math.log(18.0)
    loss = lambda y: (torch.log(y.clamp_min(1)) - target) ** 2
    k = torch.arange(0, 200, dtype=torch.float64)
    pmf = torch.distributions.Poisson(torch.tensor(lam0, dtype=torch.float64)).log_prob(k).exp()
    exact = (pmf * (loss(k + 1) - loss(k))).sum()  # d/dlambda E[L(Y)] = E[L(Y+1) - L(Y)]
    reference = torch.poisson(
        torch.full((400_000,), lam0, dtype=torch.float64),
        generator=torch.Generator().manual_seed(1),
    )
    errors = []
    for noise_gradient in (False, True):
        lam = torch.tensor(lam0, dtype=torch.float64, requires_grad=True)
        counts = sample_poisson(
            lam.expand(400_000),
            noise_gradient=noise_gradient,
            generator=torch.Generator().manual_seed(1),
        )
        assert torch.equal(counts.detach(), reference)
        errors.append(abs(torch.autograd.grad(loss(counts).mean(), lam)[0] / exact - 1).item())
    assert errors[0] > 0.3 and errors[1] < 0.05


def test_censored_pixels_have_zero_gradient():
    counts = torch.tensor([10.0, 1e9], dtype=torch.float64, requires_grad=True)
    to_uint16(counts, 1.0).sum().backward()
    assert counts.grad.tolist() == [1.0, 0.0]


def test_poisson_draw_is_reproducible_with_generator():
    m = model(0.2)
    p = torch.full((3, 7), 2.0, dtype=torch.float64)
    first = m.sample_counts(p, generator=torch.Generator().manual_seed(5))
    second = m.sample_counts(p, generator=torch.Generator().manual_seed(5))
    assert torch.equal(first, second) and not torch.equal(first, m.mean_counts(p))


def test_projection_and_acquisition_gradients():
    m = model(0.3)
    p = torch.linspace(1.0, 4.0, 21, dtype=torch.float64).reshape(3, 7).requires_grad_()
    assert torch.autograd.gradcheck(m.mean_counts, (p,))
    parameters = m.fit_parameters(["beam.log_std", "beam.log_amplitude", "log_spr"])
    loss = m.mean_counts(p).square().mean()
    gradients = torch.autograd.grad(loss, parameters)
    for parameter, gradient in zip(parameters, gradients, strict=True):
        with torch.no_grad():
            saved = parameter.clone()
            parameter.add_(1e-5)
            upper = m.mean_counts(p).square().mean()
            parameter.copy_(saved - 1e-5)
            lower = m.mean_counts(p).square().mean()
            parameter.copy_(saved)
        torch.testing.assert_close(
            gradient, (upper - lower) / 2e-5, rtol=1e-6, atol=1e-4
        )
    for likelihood in ("poisson", "gaussian"):
        zero = torch.zeros_like(p)
        assert torch.isfinite(
            torch.autograd.grad(m.nll(p, zero, likelihood=likelihood).mean(), p)[0]
        ).all()


def test_state_and_invalid_config():
    m = model()
    other = model()
    other.load_state_dict(m.state_dict())
    torch.testing.assert_close(other.incident(), m.incident())
    with pytest.raises(ValueError):
        model(-1)
    with pytest.raises(ValueError):
        m.fit_parameters(["typo"])
    with pytest.raises(ValueError):
        m.mean_counts(torch.ones(2, 2))
    with pytest.raises(ValueError):
        to_uint16(torch.ones(1), 0.0)
    with pytest.raises(ValueError):
        m.photons_per_unit(0.0)


def test_generator_writes_uint16_frames_without_metadata(tmp_path):
    from simcbctgenerator.generate_projections import DRRGenerator
    import SimpleITK as sitk

    g = DRRGenerator.__new__(DRRGenerator)
    g.acquisition = model(0.2)
    g.output_dir = tmp_path / "frames"
    g.system_config = SimpleNamespace(
        physics=SimpleNamespace(
            no_noise=False, no_scatter=False, saturation_factor=2.0
        ),
        effective_angles=[0.0, 90.0],
        pixel_size=(2.0, 1.5),
        geometry=SimpleNamespace(detector_pixels_w=7, detector_pixels_h=3),
    )
    g.convert_patient_volume = lambda patient: None
    g.set_projector = lambda iso: None
    g.create_projections = lambda angle: torch.full((3, 7), 2.0, dtype=torch.float64)
    image = g.generate_all_projections(
        SimpleNamespace(iso_center=np.zeros(3)),
        return_projections=True,
        generator=torch.Generator().manual_seed(7),
    )
    expected = g.acquisition.detector_values(
        torch.full((3, 7), 2.0, dtype=torch.float64),
        saturation_factor=2.0,
        generator=torch.Generator().manual_seed(7),
    )
    stack = sitk.GetArrayFromImage(image)
    frame = sitk.GetArrayFromImage(sitk.ReadImage(str(g.output_dir / "0000.mhd")))
    assert stack.dtype == frame.dtype == np.uint16
    np.testing.assert_array_equal(frame, stack[0])
    np.testing.assert_array_equal(frame, expected.numpy())
    assert sorted(f.name for f in g.output_dir.iterdir()) == [
        "0000.mhd", "0000.raw", "0001.mhd", "0001.raw"
    ]
    assert image.GetSpacing() == (2.0, 1.5, 1.0)
    assert image.GetOrigin() == (-6.0, -1.5, 0.0)


def test_rtk_reads_uint16_frames_as_line_integrals(tmp_path):
    itk = pytest.importorskip("itk")
    from itk import RTK as rtk
    import SimpleITK as sitk

    values = np.array([[[0, 1, 2, 100], [30000, 65534, 65535, 12345]]], dtype=np.uint16)
    sitk.WriteImage(sitk.GetImageFromArray(values), str(tmp_path / "0000.mhd"))
    reader = rtk.ProjectionsReader[itk.Image[itk.F, 3]].New()
    reader.SetFileNames([str(tmp_path / "0000.mhd")])
    reader.Update()
    expected = line_integrals_from_uint16(torch.from_numpy(values.astype(np.float64)))
    np.testing.assert_allclose(
        itk.array_from_image(reader.GetOutput()), expected.numpy(), atol=1e-5
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_matches_cpu():
    m = model(0.2)
    p = torch.linspace(1.0, 4.0, 21, dtype=torch.float64).reshape(3, 7)
    expected = m.mean_counts(p)
    torch.testing.assert_close(m.cuda().mean_counts(p.cuda()).cpu(), expected)


def test_profile_binning_and_shared_checkpoint():
    x = torch.linspace(-200, 200, 24, dtype=torch.float64)
    full = BeamProfile(x, 12, amplitude=1.07, std=150)
    binned = BeamProfile(x, 12, amplitude=1.07, std=150, binning=3)
    expected = full().reshape(4, 3, 8, 3).mean((1, 3))
    torch.testing.assert_close(binned(), expected)
    original = SharedAcquisition(binned, 5000, spr=0.2)
    restored = SharedAcquisition.from_state_dict(original.state_dict())
    torch.testing.assert_close(
        original.mean_counts(torch.ones(4, 8, dtype=torch.float64)),
        restored.mean_counts(torch.ones(4, 8, dtype=torch.float64)),
    )


def test_system_config_factory_uses_exposure_pixel_area_and_gain():
    p = SimpleNamespace(mAs=2.0, photon_gain=3.0, spr=0.7, no_scatter=False)
    g = SimpleNamespace(detector_pixels_h=6, detector_pixels_w=8, detector_offset=-2.0)
    c = SimpleNamespace(
        physics=p,
        geometry=g,
        pixel_size=(0.8, 0.6),
        bp_amplitude=1.07,
        bp_std=522.0,
        bp_floor=0.0,
        bp_ds_slope1=0.0,
        bp_ds_Afloor=0.0,
        bp_ds_edge1=0.0,
        bp_ds_edge2=0.0,
        bp_ds_slope2=0.0,
    )
    m = SharedAcquisition.from_system_config(c, photon_flux=10000)
    torch.testing.assert_close(m.incident(), m.beam() * (2 * 3 * 0.8 * 0.6 * 10000))


def test_explicit_scatter_and_beam_inverse():
    from simcbctgenerator.acquisition import corrected_line_integrals

    m = model(0.2)
    p = torch.linspace(1, 4, 21, dtype=torch.float64).reshape(3, 7)
    i0, primary, scatter = m.components(p)
    corrected, valid = corrected_line_integrals(
        to_uint16(primary + scatter, 0.1),
        photons_per_unit=0.1,
        incident_counts=i0,
        scatter_counts=scatter,
    )
    assert valid.all()
    torch.testing.assert_close(corrected, p, rtol=0, atol=1e-3)


def test_measured_profile_is_resampled_into_the_offset_frame(tmp_path):
    from simcbctgenerator.acquisition import BeamProfile

    side = 64
    columns = np.linspace(0.2, 1.0, side, dtype=np.float32)  # rises across the panel
    np.tile(columns, (side, 1)).tofile(tmp_path / "profile.raw")
    x_mm = torch.linspace(-10, 10, 32, dtype=torch.float64)
    offset = 3.0
    from simcbctgenerator.acquisition import read_xvi_beam_profile
    positions, values = read_xvi_beam_profile(tmp_path / "profile.raw", panel_width_mm=40.0)
    beam = BeamProfile(x_mm, 4, std=9.0, measured=(positions + offset, values))
    expected = np.interp((x_mm - offset).numpy(), positions, values / values.max())
    np.testing.assert_allclose(beam.bowtie()[0].numpy(), expected, rtol=1e-6)
    open_field = BeamProfile(x_mm, 4, std=9.0)()
    torch.testing.assert_close(beam(), open_field * beam.bowtie())  # incident = open field x bowtie


def test_raw_clipping_spares_pixels_behind_the_bowtie():
    m = model(0.0)
    incident = m.incident()
    relative = incident / incident.max()
    open_beam = m.open_beam_value(2.0, raw_clipping=True)
    for p in (0.0, 0.5, 2.0):
        values = m.detector_values(torch.full_like(incident, p), saturation_factor=2.0, noise=False, raw_clipping=True)
        unclipped = 2.0 * relative * math.exp(-p) < 1  # raw counts below the ceiling
        measured = -torch.log(values / open_beam)
        assert torch.allclose(measured[unclipped], torch.full_like(measured[unclipped], p), atol=2e-3)
        # A clipped pixel reads the ceiling, i.e. more attenuation than the truth.
        assert torch.allclose(measured[~unclipped], torch.log(2.0 * relative[~unclipped]), atol=2e-3)
        assert (measured[~unclipped] >= p - 1e-6).all()
