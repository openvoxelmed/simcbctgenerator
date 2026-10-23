"""CBCT projection with nanodrr: monochromatic or two-material polychromatic line integrals."""

import numpy as np
import torch
from nanodrr.data import Subject
from nanodrr.drr import DRR


def subject(image, world_from_ijk, ijk_from_world):
    """nanodrr Subject for a ZYX attenuation tensor (mm^-1); gradients reach ``image``."""
    image = image[None, None]
    return Subject(
        image, image.new_zeros(1, 1, 1, 1, 1), world_from_ijk, ijk_from_world,
        Subject._make_voxel_to_grid(image.shape).to(image.device), image.new_zeros(3),
        max_label=0, convert_to_mu=False,
    )


class NanoProjector:
    """Line integrals of a ZYX attenuation volume (mm^-1), one camera at a time.

    ``world_from_ijk`` is the volume's 4x4 LPS affine with ijk = xyz. With
    ``spectral_data`` the density is split into water and bone, linearly between
    ``T1`` and ``T2`` (density units, ``T2 > T1``), and the projection is
    ``-log sum_k s_k exp(-L_water r_water[k] - L_bone r_bone[k])`` as in the
    native polychromatic kernel. nanodrr samples trilinearly, ``n_samples`` per ray.
    ``pixel_spectrum`` (bins, H, W) replaces s_k by a per-pixel normalised spectrum,
    e.g. the beam hardened by a bowtie filter that varies across the panel.
    """

    def __init__(self, volume, world_from_ijk, *, sdd, n_samples=500, spectral_data=None, T1=0.0, T2=0.0,
                 pixel_spectrum=None):
        affine = torch.as_tensor(np.asarray(world_from_ijk), dtype=torch.float64)
        self.world_from_ijk = affine.float().to(volume.device)
        self.ijk_from_world = affine.inverse().float().to(volume.device)
        self.sdd = torch.tensor([float(sdd)], device=volume.device)
        self.n_samples = n_samples
        self.T1, self.T2 = T1, T2
        self.spectrum = None
        if spectral_data is not None:
            self.spectrum = volume.new_tensor(
                np.stack([spectral_data.spectrum, spectral_data.ratio_water, spectral_data.ratio_bone])
            )
        self.pixel_spectrum = pixel_spectrum
        self._drr, self._intrinsic = None, None
        self.update_volume(volume)

    def update_volume(self, volume):
        """Render a new ZYX attenuation volume from now on (no copy)."""
        if self.spectrum is None:
            images = [volume]
        else:
            bone = ((volume - self.T1) / (self.T2 - self.T1)).clamp(0, 1)
            images = [volume * (1 - bone), volume * bone]
        self.subjects = [subject(image, self.world_from_ijk, self.ijk_from_world) for image in images]

    def project(self, camera):
        """Line integrals ``(H, W)`` for a ``CameraProjection``."""
        intrinsic = np.asarray(camera.intrinsic.data, dtype=np.float64)
        if self._intrinsic is None or not np.array_equal(intrinsic, self._intrinsic):
            k_inv = torch.from_numpy(np.linalg.inv(intrinsic)).float()[None].to(self.sdd.device)
            self._drr = DRR(k_inv, self.sdd, camera.sensor_height, camera.sensor_width)
            self._intrinsic = intrinsic
        rt_inv = torch.as_tensor(np.asarray(camera.world_from_camera3d.data), dtype=torch.float32, device=self.sdd.device)
        lines = [self._drr(subject, rt_inv[None], n_samples=self.n_samples)[0, 0] for subject in self.subjects]
        if self.spectrum is None:
            return lines[0]
        transmission = torch.zeros_like(lines[0])
        weights = self.spectrum[0] if self.pixel_spectrum is None else self.pixel_spectrum
        for weight, ratio_water, ratio_bone in zip(weights, *self.spectrum[1:]):
            transmission += weight * torch.exp(-(lines[0] * ratio_water + lines[1] * ratio_bone))
        return -transmission.clamp_min(1e-10).log()
