from types import SimpleNamespace

import numpy as np
import pytest
import torch

from simcbctgenerator.acquisition import (
    BeamProfile,
    SharedAcquisition,
    Normalization,
    encode_counts,
    decode_counts,
    save_normalization,
    load_normalization,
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
def test_scatter_matches_legacy_numpy(attenuated):
    m = model()
    p = np.linspace(0.8, 4, 21).reshape(3, 7) if attenuated else np.full((3, 7), 0.2)
    i0 = m.incident().numpy()
    primary = np.exp(-p) * i0
    selected = primary[np.exp(-p) < 0.5]
    scatter = 1.6 * (np.percentile(selected, 5) if selected.size else i0)
    np.testing.assert_allclose(
        m.mean_counts(torch.from_numpy(p)).numpy(), primary + scatter, rtol=1e-12
    )


def test_beam_cancels_in_normalized_scatter_free_projection():
    m = model(spr=0)
    p = torch.linspace(0.2, 4, 21, dtype=torch.float64).reshape(3, 7)
    normalized = m.predict(p, domain="normalized_log", normalization=m.normalization())
    torch.testing.assert_close(normalized, p)
    assert not torch.allclose(m.mean_counts(p), m.log_fluence.exp() * (-p).exp())


@pytest.mark.parametrize("domain", ["normalized_log", "normalized_transmission"])
def test_normalization_roundtrip_and_no_double_correction(domain, tmp_path):
    m = model()
    norm = m.normalization(
        calibration=torch.linspace(0.7, 0.9, 7)[None], saturation_factor=1.3
    )
    counts = m.incident() * 0.2
    encoded = encode_counts(counts, domain=domain, normalization=norm)
    save_normalization(tmp_path / "normalization.npz", norm)
    restored = load_normalization(tmp_path / "normalization.npz")
    # Changing the model being fitted must never change decoding the measurements.
    with torch.no_grad():
        m.beam.log_amplitude.add_(0.5)
    decoded, valid = decode_counts(encoded, domain=domain, normalization=restored)
    assert valid.all()
    torch.testing.assert_close(decoded, counts)
    with pytest.raises(ValueError, match="original normalization"):
        decode_counts(encoded, domain=domain)


def test_clipping_flooring_and_invalid_data_are_masked():
    n = Normalization(
        torch.tensor(1000.0, dtype=torch.float64),
        torch.tensor(2.0, dtype=torch.float64),
    )
    counts = torch.tensor([0.0, 1.0, 20.0, 1000.0], dtype=torch.float64)
    encoded = encode_counts(counts, domain="normalized_log", normalization=n)
    decoded, valid = decode_counts(encoded, domain="normalized_log", normalization=n)
    assert valid.tolist() == [False, False, True, False]
    torch.testing.assert_close(
        decoded, torch.tensor([0.0, 0.0, 20.0, 0.0], dtype=decoded.dtype)
    )
    raw, raw_valid = decode_counts(
        torch.tensor([0.0, float("nan")]), domain="raw_counts"
    )
    assert raw.tolist() == [0, 0] and raw_valid.tolist() == [True, False]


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
        encode_counts(torch.ones(1), domain="unknown")
    with pytest.raises(ValueError):
        Normalization(torch.tensor(0.0), torch.tensor(1.0))


def test_generator_exports_same_noise_draw_and_metadata(tmp_path, monkeypatch):
    from simcbctgenerator.generate_projections import DRRGenerator
    import SimpleITK as sitk

    g = DRRGenerator.__new__(DRRGenerator)
    g.acquisition = model(0.2)
    g.calib = None
    g.output_dir = tmp_path / "logs"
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
    g.create_projections = lambda angle: np.full((3, 7), 2.0)
    calls = []

    def sample(mean):
        calls.append(mean.copy())
        return np.full_like(mean, 123.0)

    monkeypatch.setattr(np.random, "poisson", sample)
    image = g.generate_all_projections(
        SimpleNamespace(iso_center=np.zeros(3)),
        return_projections=True,
        raw_counts_dir=tmp_path / "raw",
    )
    assert len(calls) == 2
    restored = SharedAcquisition.from_state_dict(
        torch.load(tmp_path / "logs/acquisition.pt", weights_only=True)
    )
    torch.testing.assert_close(restored.incident(), g.acquisition.incident())
    raw = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "raw/0000.mhd")))
    logs = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "logs/0000.mhd")))
    norm = load_normalization(tmp_path / "logs/normalization.npz")
    decoded, valid = decode_counts(
        torch.from_numpy(logs), domain="normalized_log", normalization=norm
    )
    np.testing.assert_allclose(decoded.numpy(), raw)
    assert valid.all()
    assert image.GetSpacing() == (2.0, 1.5, 1.0)
    assert image.GetOrigin() == (-6.0, -1.5, 0.0)
    assert image.GetMetaData("simcbct.domain") == "normalized_log"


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


@pytest.mark.parametrize("domain", ["raw_counts", "normalized_log"])
def test_explicit_scatter_and_beam_inverse(domain):
    from simcbctgenerator.acquisition import corrected_line_integrals

    m = model(0.2)
    p = torch.linspace(1, 4, 21, dtype=torch.float64).reshape(3, 7)
    i0, primary, scatter = m.components(p)
    norm = m.normalization(saturation_factor=1.3)
    values = encode_counts(primary + scatter, domain=domain, normalization=norm)
    corrected, valid = corrected_line_integrals(
        values,
        domain=domain,
        normalization=norm,
        incident_counts=i0,
        scatter_counts=scatter,
    )
    assert valid.all()
    torch.testing.assert_close(corrected, p)
