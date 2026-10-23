"""Quasi-Monte Carlo scatter estimate for CBCT projections.

Photons from the source are traced through a coarse copy of the CT for a fixed
number of scatter orders. Every interaction sends the expected signal of its
scattered photon to every pixel of a coarse detector (forced detection): the
angular density of the scattering process times the probability of escaping to
the pixel at the scattered energy times the pixel's solid angle. Paths use a
scrambled Sobol sequence instead of pseudo-random numbers, so a few thousand
photons give a smooth estimate.

Materials and detector follow the polychromatic projector: the CT attenuation at
the reference energy E0 is split into water and bone between T1 and T2, both
scaled by their attenuation ratio mu(E)/mu(E0), and the detector counts photons.
Compton scattering uses Klein-Nishina times the incoherent scattering function
S(q) ~ Z(1 - (f0/Z)^2); Rayleigh scattering uses (1 + cos^2) times the
independent-atom form factor F(q)^2. Photoelectric absorption reduces the
photon weight instead of ending the path.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from nanodrr.drr import DRR

from simcbctgenerator.projector.nanodrr import subject
from simcbctgenerator.utils.physics_config import CORTICAL_BONE_COMPOSITION, CORTICAL_BONE_DENSITY

ELECTRON_KEV = 510.999
HC_KEV_ANGSTROM = 12.398420
WATER_COMPOSITION = {"H": 2 * 1.008 / 18.015, "O": 15.999 / 18.015}
TYPES = ("photo", "coh", "incoh")


def _material_mu(composition, density, energies_kev, kind):
    """Linear attenuation [cm^-1] of one interaction type over an energy grid."""
    import xraydb

    return density * sum(
        w * np.array([xraydb.mu_elam(element, 1000 * e, kind=kind) for e in energies_kev])
        for element, w in composition.items()
    )


def _form_factors(composition, q):
    """F(q)^2 and S(q) per unit mass, independent-atom approximation."""
    import xraydb

    coherent, incoherent = 0.0, 0.0
    for element, w in composition.items():
        z, atoms = xraydb.atomic_number(element), w / xraydb.atomic_mass(element)
        f0 = np.asarray(xraydb.f0(element, q.ravel())).reshape(q.shape)
        coherent = coherent + atoms * f0**2
        incoherent = incoherent + atoms * z * (1 - np.minimum(f0 / z, 1) ** 2)
    return coherent, incoherent


def _angular_tables(weights, cosines):
    """Density per steradian and inverse CDF over cos(theta), one row per energy."""
    density = weights / (2 * np.pi * np.trapezoid(weights, cosines, axis=1))[:, None]
    cdf = np.concatenate([np.zeros((len(weights), 1)), np.cumsum(
        (weights[:, 1:] + weights[:, :-1]) / 2 * np.diff(cosines), axis=1)], axis=1)
    cdf /= cdf[:, -1:]
    u = np.linspace(0, 1, len(cosines))
    inverse = np.stack([np.interp(u, row, cosines) for row in cdf])
    return density, inverse


class ScatterTables:
    """Attenuation ratios, interaction fractions and angular densities on an energy grid."""

    def __init__(self, ref_energy_kev, *, energies_kev=np.arange(10.0, 151.0), angles=1025, device="cuda"):
        self.e_min, self.e_step = float(energies_kev[0]), float(energies_kev[1] - energies_kev[0])
        cosines = np.linspace(-1, 1, angles)
        e, c = energies_kev[:, None], cosines[None]
        q = np.sqrt((1 - c) / 2) * e / HC_KEV_ANGSTROM  # sin(theta/2) / lambda [1/Angstrom]
        ratio = 1 / (1 + e / ELECTRON_KEV * (1 - c))
        klein_nishina = ratio**2 * (ratio + 1 / ratio - (1 - c**2))

        materials = [(WATER_COMPOSITION, 1.0), (CORTICAL_BONE_COMPOSITION, CORTICAL_BONE_DENSITY)]
        ratios, fractions, rayleigh, compton = [], [], [], []
        for composition, density in materials:
            parts = {kind: _material_mu(composition, density, energies_kev, kind) for kind in TYPES}
            total = sum(parts.values())
            reference = sum(_material_mu(composition, density, [ref_energy_kev], kind)[0] for kind in TYPES)
            ratios.append(total / reference)
            fractions.append(np.stack([parts[kind] / total for kind in TYPES]))
            coherent, incoherent = _form_factors(composition, q)
            rayleigh.append(_angular_tables((1 + c**2) * coherent, cosines))
            compton.append(_angular_tables(klein_nishina * incoherent, cosines))
        # Compton angles from the mixture by electron count are close to either material's; use water.
        tensor = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.ratio = tensor(ratios)                      # (material, energy)
        self.fraction = tensor(fractions)                # (material, type, energy)
        self.density = tensor([compton[0][0], rayleigh[0][0], rayleigh[1][0]])  # (process, energy, cos)
        self.inverse = tensor([compton[0][1], rayleigh[0][1], rayleigh[1][1]])  # (process, energy, u)

    def _index(self, energy):
        return ((energy - self.e_min) / self.e_step).clamp(0, self.ratio.shape[-1] - 1)

    def lookup(self, table, energy):
        """Linear interpolation of ``table`` (..., energy) at ``energy`` (any shape)."""
        index = self._index(energy)
        lower = index.floor().long().clamp(max=table.shape[-1] - 2)
        frac = index - lower
        return table[..., lower] * (1 - frac) + table[..., lower + 1] * frac

    def angular(self, table, process, energy, x):
        """Bilinear lookup of density (x = cos) or inverse CDF (x = u) for one process."""
        grid = torch.stack([2 * x - 1 if table is self.inverse else x,
                            2 * self._index(energy) / (self.ratio.shape[-1] - 1) - 1], -1)
        values = F.grid_sample(table[process][None, None], grid.reshape(1, 1, -1, 2), align_corners=True)
        return values.reshape(x.shape)


def _orthonormal(direction):
    helper = torch.where((direction[:, :1].abs() < 0.9), direction.new_tensor([1.0, 0, 0]), direction.new_tensor([0, 1.0, 0]))
    first = F.normalize(torch.cross(direction, helper, dim=-1), dim=-1)
    return first, torch.cross(direction, first, dim=-1)


class QMCScatter:
    """Scatter counts per detector pixel for one view at a time.

    ``attenuation`` is the ZYX CT in mm^-1 at E0, ``world_from_ijk`` its 4x4 LPS
    affine (ijk = xyz), and ``spectral`` the projector's SpectralData. The CT is
    averaged over ``voxel_factor``^3 blocks and scatter is evaluated on a detector
    ``detector_factor`` times coarser, then upsampled.
    """

    def __init__(self, attenuation, world_from_ijk, spectral, T1, T2, *, voxel_factor=4,
                 detector_factor=8, photons=4096, orders=5, path_samples=128, escape_samples=128,
                 quasi=True, seed=0):
        self.tables = ScatterTables(spectral.ref_energy_kev, device=attenuation.device)
        energies = torch.tensor(spectral.energies_kev, device=attenuation.device)
        self.energies, self.spectrum_cdf = energies, torch.tensor(spectral.spectrum, device=energies.device).cumsum(0)
        self.T1, self.T2, self.voxel_factor, self.detector_factor = T1, T2, voxel_factor, detector_factor
        self.photons, self.orders, self.path_samples, self.escape_samples = photons, orders, path_samples, escape_samples
        self.quasi, self.seed = quasi, seed
        f = voxel_factor
        coarse = np.diag([f, f, f, 1.0])
        coarse[:3, 3] = (f - 1) / 2
        affine = torch.as_tensor(np.asarray(world_from_ijk) @ coarse, dtype=torch.float64)
        self.world_from_ijk = affine.float().to(attenuation.device)
        self.ijk_from_world = affine.inverse().float().to(attenuation.device)
        self.update_volume(attenuation)

    def update_volume(self, attenuation):
        bone = ((attenuation - self.T1) / (self.T2 - self.T1)).clamp(0, 1)
        materials = torch.stack([attenuation * (1 - bone), attenuation * bone])
        self.materials = F.avg_pool3d(materials[None], self.voxel_factor)[0]  # (2, D, H, W), mm^-1 at E0
        self.subjects = [subject(m.contiguous(), self.world_from_ijk, self.ijk_from_world) for m in self.materials]
        self.shape_xyz = torch.tensor(self.materials.shape[1:][::-1], device=attenuation.device)

    def _sample(self, points):
        """Water and bone attenuation at E0 at world points (..., 3) -> (2, ...)."""
        ijk = points @ self.ijk_from_world[:3, :3].T + self.ijk_from_world[:3, 3]
        grid = 2 * ijk / (self.shape_xyz - 1) - 1
        values = F.grid_sample(self.materials[None], grid.reshape(1, 1, 1, -1, 3), align_corners=True)
        return values.reshape(2, *points.shape[:-1])

    def _attenuation(self, materials, energy):
        """Total attenuation (mm^-1) at ``energy`` from (2, ...) water/bone values."""
        ratio = self.tables.lookup(self.tables.ratio, energy)  # (2, ...)
        return (materials * ratio).sum(0)

    def _interact(self, position, direction, energy, weight, u, inside):
        """Force one interaction along each ray; return its point and the new weight."""
        ijk = position @ self.ijk_from_world[:3, :3].T + self.ijk_from_world[:3, 3]
        step = direction @ self.ijk_from_world[:3, :3].T
        safe = torch.where(step.abs() < 1e-9, torch.full_like(step, 1e-9), step)
        a, b = (-0.5 - ijk) / safe, (self.shape_xyz - 0.5 - ijk) / safe
        t0 = torch.minimum(a, b).amax(-1).clamp_min(0) if not inside else torch.zeros_like(energy)
        t1 = torch.maximum(a, b).amin(-1).clamp_min(0)
        t1 = torch.maximum(t1, t0)
        length = (t1 - t0) / self.path_samples
        t = t0[:, None] + length[:, None] * (torch.arange(self.path_samples, device=t0.device) + 0.5)
        mu = self._attenuation(self._sample(position[:, None] + t[..., None] * direction[:, None]), energy[:, None])
        tau = (mu * length[:, None]).cumsum(1)
        interacting = -torch.expm1(-tau[:, -1])
        target = -torch.log1p(-interacting * u)
        j = torch.searchsorted(tau, target[:, None]).clamp(max=self.path_samples - 1)[:, 0]
        before = torch.where(j > 0, tau.gather(1, (j - 1).clamp_min(0)[:, None])[:, 0], torch.zeros_like(target))
        mu_j = mu.gather(1, j[:, None])[:, 0]
        distance = t0 + length * j + ((target - before) / mu_j.clamp_min(1e-12)).clamp(0)
        distance = torch.minimum(distance, t1)
        return position + distance[:, None] * direction, weight * interacting

    def _paths(self, camera, sdd, incident):
        """Interaction points with direction, energy, weight and process probabilities."""
        device = incident.device
        dims = 4 + 5 * self.orders
        if self.quasi:
            u = torch.quasirandom.SobolEngine(dims, scramble=True, seed=self.seed).draw(self.photons).to(device)
        else:
            u = torch.rand(self.photons, dims, device=device, generator=torch.Generator(device).manual_seed(self.seed))
        u = u.clamp(1e-7, 1 - 1e-7)
        height, width = incident.shape
        cdf = incident.flatten().cumsum(0)
        pixel = torch.searchsorted(cdf, (u[:, 0] * cdf[-1]).contiguous()).clamp(max=height * width - 1)
        uv = torch.stack([pixel % width + u[:, 1], pixel // width + u[:, 2], torch.ones_like(u[:, 1])], -1)
        energy = self.energies[torch.searchsorted(self.spectrum_cdf, (u[:, 3] * self.spectrum_cdf[-1]).contiguous()).clamp(max=len(self.energies) - 1)]
        world_from_camera = torch.as_tensor(np.asarray(camera.world_from_camera3d.data), dtype=torch.float32, device=device)
        k_inv = torch.linalg.inv(torch.as_tensor(np.asarray(camera.intrinsic.data), dtype=torch.float64)).float().to(device)
        position = world_from_camera[:3, 3].expand(self.photons, 3)
        direction = F.normalize((sdd * uv @ k_inv.T) @ world_from_camera[:3, :3].T, dim=-1)
        weight = torch.full_like(energy, 1.0)

        events = []
        for order in range(self.orders):
            du = u[:, 4 + 5 * order: 9 + 5 * order]
            position, weight = self._interact(position, direction, energy, weight, du[:, 0], inside=order > 0)
            materials = self._sample(position)  # (2, N)
            ratio = self.tables.lookup(self.tables.ratio, energy)
            fraction = self.tables.lookup(self.tables.fraction, energy)  # (2, type, N)
            parts = materials[:, None] * ratio[:, None] * fraction        # (2, type, N) mm^-1
            photo, rayleigh, compton = parts.sum(0)
            scatter = (rayleigh + compton).clamp_min(1e-12)
            weight = weight * scatter / (scatter + photo)
            p_compton, p_water = compton / scatter, parts[0, 1] / rayleigh.clamp_min(1e-12)
            events.append((position, direction, energy, weight, p_compton, rayleigh / scatter * p_water,
                           rayleigh / scatter * (1 - p_water)))
            # Choose the process and angle that continue the path.
            is_compton = du[:, 1] < p_compton
            process = torch.where(is_compton, 0, torch.where(du[:, 2] < p_water, 1, 2))
            cosine = torch.zeros_like(energy)
            for k in range(3):
                chosen = process == k
                if chosen.any():
                    cosine[chosen] = self.tables.angular(self.tables.inverse, k, energy[chosen], du[chosen, 3])
            first, second = _orthonormal(direction)
            phi = 2 * math.pi * du[:, 4]
            sine = (1 - cosine**2).clamp_min(0).sqrt()
            direction = F.normalize(cosine[:, None] * direction + sine[:, None] * (
                phi.cos()[:, None] * first + phi.sin()[:, None] * second), dim=-1)
            energy = torch.where(is_compton, energy / (1 + energy / ELECTRON_KEV * (1 - cosine)), energy)
        return [torch.cat(column) for column in zip(*events)], world_from_camera, k_inv

    def __call__(self, camera, sdd, incident, *, batch=512):
        """Expected scatter counts (H, W) for a CameraProjection, SDD in mm and incident counts (H, W)."""
        (position, incoming, energy, weight, p_compton, p_water, p_bone), world_from_camera, k_inv = (
            self._paths(camera, sdd, incident))
        f = self.detector_factor
        height, width = incident.shape[0] // f, incident.shape[1] // f
        assert k_inv[2].tolist() == [0.0, 0.0, 1.0], "intrinsics must have a [0, 0, 1] last row"
        coarse_k_inv = k_inv @ torch.diag(k_inv.new_tensor([f, f, 1.0]))
        v, u = torch.meshgrid(torch.arange(height, device=incident.device) + 0.5,
                              torch.arange(width, device=incident.device) + 0.5, indexing="ij")
        pixels = sdd * torch.stack([u, v, torch.ones_like(u)], -1).reshape(-1, 3) @ coarse_k_inv.T  # camera frame
        area = (sdd * k_inv[0, 0]) * (sdd * k_inv[1, 1])  # one full-resolution pixel, mm^2
        rotation, source = world_from_camera[:3, :3], world_from_camera[:3, 3]
        total = torch.zeros(height * width, device=incident.device)
        for start in range(0, len(position), batch):
            x = position[start:start + batch]
            offset = (source - x) @ rotation  # source relative to x, in the camera frame
            target = pixels[None] + offset[:, None]  # pixel relative to x, (B, P, 3)
            depth = sdd + offset[:, 2]
            k_x = (sdd * coarse_k_inv)[None].repeat(len(x), 1, 1)
            k_x[:, :, 2] += offset
            k_x = k_x / depth[:, None, None]
            drr = DRR(k_x, depth, height, width)
            pose = world_from_camera.clone().expand(len(x), 4, 4).clone()
            pose[:, :3, 3] = x
            water, bone = (drr(s, pose, n_samples=self.escape_samples).reshape(len(x), -1) for s in self.subjects)
            distance = target.norm(dim=-1)
            cosine = ((target / distance[..., None]) * (incoming[start:start + batch] @ rotation)[:, None]).sum(-1)
            e = energy[start:start + batch, None].expand_as(cosine)
            e_compton = e / (1 + e / ELECTRON_KEV * (1 - cosine))
            ratio_c = self.tables.lookup(self.tables.ratio, e_compton)
            ratio_r = self.tables.lookup(self.tables.ratio, e)
            escape_c = torch.exp(-(water * ratio_c[0] + bone * ratio_c[1]))
            escape_r = torch.exp(-(water * ratio_r[0] + bone * ratio_r[1]))
            density = lambda k: self.tables.angular(self.tables.density, k, e, cosine)
            signal = (p_compton[start:start + batch, None] * density(0) * escape_c
                      + (p_water[start:start + batch, None] * density(1)
                         + p_bone[start:start + batch, None] * density(2)) * escape_r)
            solid_angle = area * target[..., 2].abs() / distance**3
            total += (weight[start:start + batch, None] * signal * solid_angle).sum(0)
        scatter = total.reshape(1, 1, height, width) * (incident.sum() / self.photons)
        scatter = F.interpolate(scatter, size=(height * f, width * f), mode="bilinear", align_corners=False)
        rows, columns = incident.shape  # edge pixels beyond the last full block repeat its values
        return F.pad(scatter, (0, columns - width * f, 0, rows - height * f), mode="replicate")[0, 0]
