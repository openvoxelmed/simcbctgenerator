"""PyTorch autograd binding to the original CUDA texture projector.

Explicitly import this module to use the native backend. Extension compilation
is cached by PyTorch; build and CUDA errors propagate without a fallback.
"""

from functools import cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.cpp_extension import load
from torch.autograd.function import once_differentiable


@cache
def load_extension():
    return load(
        name="simcbct_texture_projector",
        sources=[str(Path(__file__).parent / "cuda/torch_binding.cu")],
        extra_cuda_cflags=["-O3"],
    )


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, volume, geometry, spectrum, texture, shape, step, distance, threads, t1, t2
    ):
        ctx.save_for_backward(volume, geometry, spectrum)
        ctx.settings = (step, distance, threads, t1, t2)
        return texture.project(
            geometry.detach(),
            *shape,
            step,
            distance,
            threads,
            spectrum.detach(),
            t1,
            t2,
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        volume, geometry, spectrum = ctx.saved_tensors
        step, distance, threads, t1, t2 = ctx.settings
        need_volume, need_geometry = ctx.needs_input_grad[:2]
        grad_volume, grad_geometry = load_extension().backward(
            volume.detach(),
            geometry.detach(),
            upstream.contiguous(),
            step,
            distance,
            threads,
            spectrum.detach(),
            t1,
            t2,
            need_volume,
            need_geometry,
        )
        return (
            grad_volume if need_volume else None,
            grad_geometry if need_geometry else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class CudaProjector:
    """Keep a CUDA texture resident and return projections as CUDA tensors.

    Volume: contiguous CUDA float32 (D,H,W). Geometry: contiguous CUDA float32
    (33,), prepared by ``prepare_geometry``. Projection: (H,W), transposed
    storage as in the original kernel. CT gradients use the exact nearest
    adjoint. Geometry gradients require explicit ``pose_gradient="trilinear"``:
    these are surrogate gradients, while forward stays nearest neighbour.
    Only camera source and ray-matrix entries of packed geometry differentiate;
    volume bounds and the world-to-index affine are fixed. First derivatives only.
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
        pose_gradient=None,
    ):
        assert volume.is_cuda and volume.dtype == torch.float32
        assert volume.ndim == 3 and volume.is_contiguous()
        assert step > 0 and max_ray_length_mm > 0 and 0 < threads <= 32
        assert pose_gradient in (None, "trilinear")
        self.texture = load_extension().TextureProjector(volume.detach())
        self._volume = volume
        self._volume_version = None if volume.is_inference() else volume._version
        self.pose_gradient = pose_gradient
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

    @property
    def volume(self):
        """The tensor currently mirrored in the CUDA texture."""
        return self._volume

    def update_volume(self, volume):
        """Copy a new ZYX attenuation tensor into the resident CUDA texture."""
        self.texture.update(volume.detach())
        self._volume = volume
        self._volume_version = None if volume.is_inference() else volume._version

    def project(self, geometry, detector_shape):
        """Launch on PyTorch's current CUDA stream; no CPU output transfer."""
        height, width = detector_shape
        assert (
            self._volume_version is None
            or self._volume._version == self._volume_version
        ), "Call update_volume after changing CT values"
        if torch.is_grad_enabled() and (
            self._volume.requires_grad or geometry.requires_grad
        ):
            assert not geometry.requires_grad or self.pose_gradient == "trilinear", (
                'Camera gradients require explicit pose_gradient="trilinear"'
            )
            return _Project.apply(
                self._volume,
                geometry,
                self.spectrum,
                self.texture,
                detector_shape,
                self.step,
                self.max_ray_length_mm,
                self.threads,
                self.T1,
                self.T2,
            )
        return self.texture.project(
            geometry.detach(),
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


def prepare_differentiable_geometry(volume, world_from_camera, intrinsics):
    """Pack a differentiable camera-to-world (4,4) and intrinsics (3,3).

    The Volume's world-to-index affine is fixed. Tensor geometry arithmetic can
    round differently from legacy NumPy preparation; use ``prepare_geometry``
    for fixed-camera bitwise parity. Matrices may be float32 or float64; packed
    kernel input is float32 and the cast remains connected to autograd.
    """
    assert world_from_camera.shape == (4, 4) and intrinsics.shape == (3, 3)
    inverse = world_from_camera.new_tensor(volume.ijk_from_world.data[:3])
    source = inverse[:, :3] @ world_from_camera[:3, 3] + inverse[:, 3]
    rays = world_from_camera[:3, :3] @ torch.linalg.inv(intrinsics)
    fixed = world_from_camera.new_tensor(
        np.concatenate(
            (
                [-0.5] * 3,
                np.asarray(volume.shape) - 0.5,
                volume.spacing,
            )
        )
    )
    return torch.cat((fixed, source, rays.flatten(), inverse.flatten())).float()
