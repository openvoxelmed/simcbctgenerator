"""QMC scatter: physics tables, the forced-detection estimator, and the DRRGenerator option."""

import math

import numpy as np
import pytest
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from simcbctgenerator.generate_projections import DRRGenerator
from simcbctgenerator.projector import CBCT, geo
from simcbctgenerator.scatter import ELECTRON_KEV, QMCScatter, ScatterTables, _orthonormal
from simcbctgenerator.utils.config import CBCTSystemConfig, Vendor
from simcbctgenerator.utils.physics_config import generate_spectral_data

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_angular_densities_are_normalised_and_fractions_match_xraydb():
    import xraydb

    tables = ScatterTables(60.0, device="cpu")
    cosine = torch.linspace(-1, 1, 20001)
    for process in range(3):
        density = tables.angular(tables.density, process, torch.full_like(cosine, 60.0), cosine)
        assert abs(2 * math.pi * torch.trapezoid(density, cosine).item() - 1) < 1e-3
    fractions = tables.lookup(tables.fraction, torch.tensor(60.0))[0]  # water: photo, coh, incoh
    expected = [xraydb.material_mu("H2O", 60000.0, density=1.0, kind=k) for k in ("photo", "coh", "incoh")]
    np.testing.assert_allclose(fractions.numpy(), np.array(expected) / sum(expected), rtol=1e-3)
    assert tables.lookup(tables.ratio, torch.tensor(60.0)).tolist() == pytest.approx([1.0, 1.0], abs=1e-5)


@pytest.fixture(scope="module")
def phantom():
    """Water cylinder with a bone rod on a 2 mm grid, its affine, spectrum and thresholds."""
    n, spacing = 96, 2.0
    axis = (torch.arange(n, dtype=torch.float32) - (n - 1) / 2) * spacing
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    spectral = generate_spectral_data(kvp=120.0)
    mu = spectral.mu_ref_water / 10  # water at E0, mm^-1
    volume = torch.where(x**2 + y**2 < 70**2, mu, 0.0) * (z.abs() < 60)
    volume = torch.where(((x - 30) ** 2 + y**2 < 12**2) & (z.abs() < 60), 2.2 * mu, volume)
    world_from_ijk = np.diag([spacing, spacing, spacing, 1.0])
    world_from_ijk[:3, 3] = -(n - 1) / 2 * spacing
    return volume.cuda(), world_from_ijk, spectral, 1.2 * mu, 2.0 * mu


def _analog(scatter, camera, sdd, incident, photons, bins, orders, seed=1):
    """Analog Monte Carlo with the same volume and physics: counts per full pixel on a coarse grid."""
    device, t = incident.device, scatter.tables
    world_from_camera = torch.as_tensor(np.asarray(camera.world_from_camera3d.data), dtype=torch.float32, device=device)
    K = torch.as_tensor(np.asarray(camera.intrinsic.data), dtype=torch.float32, device=device)
    k_inv, (R, source) = torch.linalg.inv(K.double()).float(), (world_from_camera[:3, :3], world_from_camera[:3, 3])
    H, W = incident.shape
    cdf = incident.flatten().cumsum(0)
    hist = torch.zeros(H // bins * (W // bins), device=device, dtype=torch.float64)
    generator = torch.Generator(device).manual_seed(seed)
    batch = 1 << 20
    for _ in range(photons // batch):
        u = torch.rand(batch, 4 + 5 * (orders + 1), device=device, generator=generator).clamp(1e-7, 1 - 1e-7)
        pixel = torch.searchsorted(cdf, (u[:, 0] * cdf[-1]).contiguous()).clamp(max=H * W - 1)
        uv = torch.stack([pixel % W + u[:, 1], pixel // W + u[:, 2], torch.ones_like(u[:, 1])], -1)
        index = torch.searchsorted(scatter.spectrum_cdf, (u[:, 3] * scatter.spectrum_cdf[-1]).contiguous())
        energy = scatter.energies[index.clamp(max=len(scatter.energies) - 1)]
        position = source.expand(batch, 3).clone()
        direction = F.normalize((sdd * uv @ k_inv.T) @ R.T, dim=-1)
        alive = torch.ones(batch, dtype=torch.bool, device=device)
        for order in range(orders + 1):
            du = u[:, 4 + 5 * order: 9 + 5 * order]
            # Analog free path: the forced-interaction sampler at u' = 1 - exp(-tau) / (1 - exp(-tau_max)).
            ijk = position @ scatter.ijk_from_world[:3, :3].T + scatter.ijk_from_world[:3, 3]
            step = direction @ scatter.ijk_from_world[:3, :3].T
            safe = torch.where(step.abs() < 1e-9, torch.full_like(step, 1e-9), step)
            a, b = (-0.5 - ijk) / safe, (scatter.shape_xyz - 0.5 - ijk) / safe
            t0 = torch.zeros_like(energy) if order else torch.minimum(a, b).amax(-1).clamp_min(0)
            t1 = torch.maximum(torch.maximum(a, b).amin(-1).clamp_min(0), t0)
            length = (t1 - t0) / scatter.path_samples
            ts = t0[:, None] + length[:, None] * (torch.arange(scatter.path_samples, device=device) + 0.5)
            mu = scatter._attenuation(scatter._sample(position[:, None] + ts[..., None] * direction[:, None]), energy[:, None])
            tau = (mu * length[:, None]).cumsum(1)
            target = -torch.log(du[:, 0])
            leaving = alive & (target >= tau[:, -1])
            if order:
                q, dc = (position[leaving] - source) @ R, direction[leaving] @ R
                s = (sdd - q[:, 2]) / dc[:, 2]
                hit = q + s[:, None] * dc
                pix = (hit / hit[:, 2:3]) @ K.T
                col, row = (pix[:, 0] // bins).long(), (pix[:, 1] // bins).long()
                ok = (dc[:, 2] > 0) & (s > 0) & (col >= 0) & (col < W // bins) & (row >= 0) & (row < H // bins)
                hist.index_add_(0, (row * (W // bins) + col)[ok], torch.ones(int(ok.sum()), device=device, dtype=torch.float64))
            alive &= target < tau[:, -1]
            if order == orders:
                break
            j = torch.searchsorted(tau, target[:, None]).clamp(max=scatter.path_samples - 1)[:, 0]
            before = torch.where(j > 0, tau.gather(1, (j - 1).clamp_min(0)[:, None])[:, 0], torch.zeros_like(target))
            d = t0 + length * j + ((target - before) / mu.gather(1, j[:, None])[:, 0].clamp_min(1e-12)).clamp(0)
            position = position + torch.where(alive, torch.minimum(d, t1), 0)[:, None] * direction
            parts = scatter._sample(position)[:, None] * t.lookup(t.ratio, energy)[:, None] * t.lookup(t.fraction, energy)
            photo, rayleigh, compton = parts.sum(0)
            r = du[:, 1] * (photo + rayleigh + compton)
            alive &= r >= photo
            is_compton = r >= photo + rayleigh
            process = torch.where(is_compton, 0, torch.where(du[:, 2] * rayleigh < parts[0, 1], 1, 2))
            cosine = torch.zeros_like(energy)
            for k in range(3):
                if (chosen := process == k).any():
                    cosine[chosen] = t.angular(t.inverse, k, energy[chosen], du[chosen, 3])
            first, second = _orthonormal(direction)
            phi = 2 * math.pi * du[:, 4]
            sine = (1 - cosine**2).clamp_min(0).sqrt()
            direction = F.normalize(cosine[:, None] * direction + sine[:, None] * (
                phi.cos()[:, None] * first + phi.sin()[:, None] * second), dim=-1)
            energy = torch.where(is_compton, energy / (1 + energy / ELECTRON_KEV * (1 - cosine)), energy)
    counts = hist.reshape(H // bins, W // bins) * (incident.sum().double() / (photons // batch * batch)) / bins**2
    return counts.float()


@cuda
def test_forced_detection_matches_analog_monte_carlo(phantom):
    volume, world_from_ijk, spectral, t1, t2 = phantom
    view = CBCT(isocenter=geo.point(0, 0, 0), alpha=180, beta=90, sensor_height=128, sensor_width=128,
                pixel_size=3.2, source_to_detector_distance=1536, source_to_isocenter_vertical_distance=1000,
                rotate_camera_left=False).get_camera_projection()
    incident = torch.full((128, 128), 1e5, device="cuda")
    scatter = QMCScatter(volume, world_from_ijk, spectral, t1, t2, orders=2, photons=16384, voxel_factor=2)
    estimate = F.avg_pool2d(scatter(view, 1536, incident)[None, None], 16)[0, 0]
    analog = _analog(scatter, view, 1536, incident, photons=16 << 20, bins=16, orders=2)
    ratio = estimate / analog
    assert abs(estimate.sum() / analog.sum() - 1) < 0.02
    assert (ratio - 1).abs().median() < 0.04  # analog noise is about 2-3 % per bin


@cuda
def test_drr_generator_reuses_one_qmc_map_per_block(tmp_path):
    n, spacing = 64, 3.0
    image = sitk.GetImageFromArray(np.where(
        np.add.outer(np.zeros(n), np.add.outer((np.arange(n) - 31.5) ** 2, (np.arange(n) - 31.5) ** 2)) < 25**2,
        0.0, -1000.0).astype(np.float32))
    image.SetSpacing([spacing] * 3)
    image.SetOrigin([-(n - 1) / 2 * spacing] * 3)
    patient = type("Patient", (), dict(ct_image=image, ct_array=sitk.GetArrayFromImage(image), iso_center=np.zeros(3)))
    config = (CBCTSystemConfig.for_vendor(Vendor.ELEKTA)
              .with_geometry(angle_increments=45.0, detector_pixels_h=128, detector_pixels_w=128)
              .with_physics(no_noise=True, scatter_model="qmc", scatter_view_step=3, scatter_photons=1024, scatter_orders=2))
    frames = {}
    for model in ("flat", "qmc"):
        generator = DRRGenerator(system_config=config.with_physics(scatter_model=model))
        generator.convert_patient_volume(patient)
        generator.set_projector()
        frames[model] = torch.stack([f for f,_,_ in generator.frames()]).cpu().numpy()
    maps = [generator.scatter_map(i) for i in range(6)]
    assert maps[0] is maps[2] and maps[3] is maps[5] and maps[0] is not maps[3]
    assert maps[0].min() > 0 and not torch.equal(maps[0], maps[3])
    assert frames["qmc"].shape == frames["flat"].shape and (frames["qmc"] != frames["flat"]).any()
