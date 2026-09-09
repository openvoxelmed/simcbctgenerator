"""Forward-only PyTorch binding to the original CUDA texture projector.

Explicitly import this module to use the native backend. Extension compilation
is cached by PyTorch; build and CUDA errors propagate without a fallback.
"""

from functools import cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.cpp_extension import load


@cache
def load_extension():
    return load(
        name="simcbct_texture_projector",
        sources=[str(Path(__file__).parent / "cuda/torch_binding.cu")],
        extra_cuda_cflags=["-O3"],
    )


class CudaProjector:
    """Keep a CUDA texture resident and return projections as CUDA tensors.

    Volume: contiguous CUDA float32 (D,H,W). Geometry: contiguous CUDA float32
    (33,), prepared by ``prepare_geometry``. Projection: (H,W), transposed
    storage as in the original kernel. Inputs must not require gradients.
    """

    def __init__(
        self,
        volume,
        *,
        step=0.1,
        max_ray_length_mm=1000,
        threads=16,
        spectral_data=None,
        T1=0.0,
        T2=0.0,
    ):
        assert volume.is_cuda and volume.dtype == torch.float32
        assert volume.ndim == 3 and volume.is_contiguous() and not volume.requires_grad
        assert step > 0 and max_ray_length_mm > 0 and 0 < threads <= 32
        self.texture = load_extension().TextureProjector(volume)
        self.step = step
        self.max_ray_length_mm = max_ray_length_mm
        self.threads = threads
        self.T1, self.T2 = T1, T2
        self.spectrum = (
            volume.new_empty((3, 0))
            if spectral_data is None
            else volume.new_tensor(
                [
                    spectral_data.spectrum,
                    spectral_data.ratio_water,
                    spectral_data.ratio_bone,
                ]
            )
        )

    def update_volume(self, volume):
        """Copy a new ZYX attenuation tensor into the resident CUDA texture."""
        self.texture.update(volume)

    def project(self, geometry, detector_shape):
        """Launch on PyTorch's current CUDA stream; no CPU output transfer."""
        height, width = detector_shape
        return self.texture.project(
            geometry,
            height,
            width,
            self.step,
            self.max_ray_length_mm,
            self.threads,
            self.spectrum,
            self.T1,
            self.T2,
        )


def prepare_geometry(volume, camera, *, device):
    """Use the legacy NumPy arithmetic, including rounding before GPU upload.

    ``volume`` is the existing XYZ Volume and ``camera`` a CameraProjection.
    Geometry may be prepared once for fixed views, or per call for moving views.
    """
    source = np.asarray(camera.get_center_in_world())
    source_ijk = (volume.ijk_from_world.data @ np.append(source, 1))[:3]
    geometry = np.concatenate(
        (
            [-0.5] * 3,
            np.asarray(volume.shape) - 0.5,
            volume.spacing,
            source_ijk,
            camera.world_from_index[:-1, :].ravel(),
            volume.ijk_from_world.data.ravel()[:12],
        )
    ).astype(np.float32)
    return torch.tensor(geometry, device=device)
