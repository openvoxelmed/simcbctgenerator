import numpy as np
import pytest
import SimpleITK as sitk
import torch

from simcbctgenerator import Acquisition, MotionConfig, Simulator, scanner_config
from simcbctgenerator.cli.simulate import main

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def small_config(scanner="elekta_xvi", quality="balanced"):
    config = (
        scanner_config(scanner, quality)
        .with_geometry(
            detector_pixels_w=96,
            detector_pixels_h=96,
            angle_increments=15.0,
        )
        .with_physics(photon_flux=4.16e5, scatter_photons=128, scatter_orders=2)
    )
    config.reconstruction_volume.recon_size = [48] * 3
    config.reconstruction_volume.recon_spacing = [4.0] * 3
    config.reconstruction_volume.recon_origin = [-94.0] * 3
    return config


def water():
    z, y, x = np.ogrid[-24:24, -24:24, -24:24]
    image = sitk.GetImageFromArray(
        np.where((x * x + y * y < 18**2) & (abs(z) < 22), 0, -1000).astype(np.float32)
    )
    image.SetSpacing([4.0] * 3)
    return image


def test_scanner_is_independent_of_filter():
    assert (
        scanner_config("varian_obi")
        .with_physics(filtration_material="Al")
        .gantry_angle(7)
        == 97
    )
    assert (
        scanner_config("elekta_xvi")
        .with_physics(filtration_material="Ti")
        .gantry_angle(7)
        == 187
    )
    with pytest.raises(ValueError):
        Simulator("unknown")


def test_cli_rejects_conflicting_options():
    with pytest.raises(SystemExit) as exc:
        main(["run", "missing", "out", "--no-scatter", "--scatter-correction"])
    assert exc.value.code == 2


@cuda
def test_replay(tmp_path):
    scan = Simulator(config=small_config()).acquire(water(), seed=12)
    path = tmp_path / "frames.npz"
    scan.save(path)
    replay = Acquisition.load(path)
    assert replay.seed == 12
    assert replay.scatter.shape == (3, 96, 96)
    raw = replay.line_integrals(
        scatter_correction=False, beam_hardening_correction=False
    )
    np.testing.assert_allclose(
        raw, -np.log(scan.frames.clip(min=1).astype(float) / scan.open_beam), atol=1e-6
    )
    scatter = replay.line_integrals(beam_hardening_correction=False)
    corrected = replay.line_integrals()
    assert np.any(scatter != raw) and np.any(scatter != corrected)
    np.testing.assert_array_equal(replay.frames, scan.frames)
    np.testing.assert_array_equal(corrected, scan.line_integrals())
    out = tmp_path / "corrected.mha"
    main(["reconstruct", str(path), str(out)])
    assert sitk.ReadImage(str(out)).GetSize() == (48, 48, 48)


@cuda
def test_zero_motion_polychromatic(monkeypatch):
    # A water cylinder lacks the bone and distant tissue required by the pelvis heuristic.
    class ZeroField(torch.nn.Module):
        def forward(self, time):
            return torch.zeros((48, 48, 48, 3), device="cuda")

    monkeypatch.setattr(
        "simcbctgenerator.generate_4d_ct.pelvis_motion", lambda *a, **k: ZeroField()
    )
    config = small_config()
    sim = Simulator(config=config)
    image = water()
    static = sim.acquire(image, noise=False, scatter=False)
    motion = MotionConfig(
        motion_type="PELVIS",
        amplitude_breathing=0,
        frequency_breathing=15,
        time_per_projection=0.1,
        uncertainty=0,
        seed=1,
    )
    moving = sim.acquire(
        image, motion=motion, motion_surrogate=image > -500, noise=False, scatter=False
    )
    np.testing.assert_allclose(moving.frames, static.frames, atol=2)
    with pytest.raises(ValueError, match="No scatter"):
        static.line_integrals(scatter_correction=True)


@cuda
def test_cli_acquire(tmp_path, monkeypatch):
    monkeypatch.setattr("simcbctgenerator.simulator.scanner_config", small_config)
    ct = tmp_path / "ct.mha"
    sitk.WriteImage(water(), str(ct))
    archive = tmp_path / "scan.npz"
    main(
        [
            "acquire",
            str(ct),
            str(archive),
            "--scanner",
            "varian_obi",
            "--quality",
            "fast",
            "--no-noise",
        ]
    )
    scan = Acquisition.load(archive)
    assert scan.config.vendor == "varian" and scan.config.physics.no_noise
    assert scan.scatter.shape == (24,)
    assert np.isfinite(scan.line_integrals()).all()
