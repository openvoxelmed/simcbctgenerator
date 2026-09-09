"""NumPy simulation interface backed by the PyTorch projector.

Use TorchProjector directly for differentiable tensor fitting. This adapter
preserves the simulation pipeline's Volume, camera, and NumPy-output interface.
The original CUDA implementation is available in projector.legacy.
"""

import numpy as np
import torch

from .differentiable import TorchProjector
from .volume import Volume


class Projector:
    """Nearest-neighbour projection with optional water/bone spectral weighting.

    ``torch_device`` explicitly selects the execution device. ``compile`` enables
    torch.compile; its startup cost is paid on the first projection. ``threads``
    is retained for existing callers but only controls the legacy CUDA kernel.
    """

    def __init__(
        self,
        volume,
        camera_intrinsics=None,
        device=None,
        step=0.1,
        source_to_detector_distance=-1,
        threads=16,
        spectral_data=None,
        T1=0.0,
        T2=0.0,
        *,
        torch_device="cuda",
        compile=False,
        ray_chunk_size=512,
    ):
        self.volumes = [volume] if isinstance(volume, Volume) else list(volume)
        assert len(self.volumes) == 1
        assert step > 0
        self.device = device
        self._camera_intrinsics = camera_intrinsics
        self._source_to_detector_distance = source_to_detector_distance
        self.step = step
        self.spectral_data = spectral_data
        self.T1, self.T2 = T1, T2
        self.torch_device = torch.device(torch_device)
        self.compile = compile
        self.ray_chunk_size = ray_chunk_size
        self.initialized = False

    @property
    def volume(self):
        return self.volumes[0]

    @property
    def camera_intrinsics(self):
        if self.device is not None:
            return self.device.camera_intrinsics
        assert self._camera_intrinsics is not None
        return self._camera_intrinsics

    @property
    def source_to_detector_distance(self):
        if self.device is not None:
            return self.device.source_to_detector_distance
        return self._source_to_detector_distance

    def initialize(self):
        assert not self.initialized
        # Volume stores XYZ; the tensor projector takes ZYX.
        self._density = torch.as_tensor(
            self.volume.data.transpose(2, 1, 0).copy(),
            dtype=torch.float32,
            device=self.torch_device,
        )
        self._projectors = {}
        if self.spectral_data is not None:
            sd = self.spectral_data
            self._spectrum = self._density.new_tensor(sd.spectrum)
            self._ratios = self._density.new_tensor(
                np.stack((sd.ratio_water, sd.ratio_bone))
            )
        self._prepare_materials()
        self.initialized = True

    def _prepare_materials(self):
        if self.spectral_data is None:
            self._materials = self._density[None, None]
            return
        density = self._density.clamp_min(0)
        if self.T2 > self.T1:
            bone = ((density - self.T1) / (self.T2 - self.T1)).clamp(0, 1)
        else:
            bone = (density > self.T1).to(density.dtype)
        self._materials = torch.stack((density * (1 - bone), density * bone))[None]

    def update_volume_textures(self, volume):
        """Replace attenuation with the pipeline's ZYX CuPy array via DLPack."""
        assert self.initialized
        density = torch.from_dlpack(volume)
        assert density.shape == self._density.shape
        assert (
            density.device == self._density.device
            and density.dtype == self._density.dtype
        )
        self._density.copy_(density)
        self._prepare_materials()

    def _projector(self, camera):
        distance = self.source_to_detector_distance
        if distance <= 0:
            distance = (
                1000.0  # The legacy API's documented unspecified-distance convention.
            )
        elif self.device is not None:
            distance = np.sqrt(
                distance**2
                + self.device.detector_height**2
                + self.device.detector_width**2
            )
        shape = (camera.sensor_height, camera.sensor_width)
        key = (shape, float(distance))
        if key not in self._projectors:
            affine = self._density.new_tensor(self.volume.world_from_ijk.data)
            spacing = torch.linalg.vector_norm(affine[:3, :3], dim=0)
            projector = TorchProjector(
                tuple(self._density.shape),
                shape,
                spacing_xyz=spacing,
                origin_lps=affine[:3, 3],
                direction_lps=affine[:3, :3] / spacing,
                step_mm=self.step,
                max_ray_length_mm=float(distance),
                ray_chunk_size=self.ray_chunk_size,
            )
            if self.compile:
                projector = torch.compile(projector, fullgraph=True)
            self._projectors[key] = projector
        return self._projectors[key]

    @torch.no_grad()
    def project(self, *camera_projections):
        assert self.initialized
        if not camera_projections:
            assert self.device is not None
            camera_projections = (self.device.get_camera_projection(),)
        camera = camera_projections[0]
        assert all(
            p.intrinsic.sensor_size == camera.intrinsic.sensor_size
            for p in camera_projections
        )
        projector = self._projector(camera)
        poses = self._density.new_tensor(
            np.stack([p.world_from_camera3d.data for p in camera_projections])
        )
        intrinsics = self._density.new_tensor(
            np.stack([p.intrinsic.data for p in camera_projections])
        )
        materials = self._materials.expand(len(camera_projections), -1, -1, -1, -1)
        integral = projector(materials, poses, intrinsics)
        if self.spectral_data is None:
            output = integral[:, 0]
        else:
            attenuation = torch.einsum("vchw,ce->vehw", integral, self._ratios)
            transmission = (
                self._spectrum[None, :, None, None] * torch.exp(-attenuation)
            ).sum(1)
            output = -transmission.clamp_min(1e-10).log()
        result = output.cpu().numpy()
        return result[0] if len(result) == 1 else result

    def free(self):
        if self.initialized:
            self._projectors.clear()
            del self._density, self._materials
            if self.spectral_data is not None:
                del self._spectrum, self._ratios
        self.initialized = False

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, *_):
        self.free()

    def __call__(self, *camera_projections):
        return self.project(*camera_projections)
