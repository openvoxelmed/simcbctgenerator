"""Cone-beam line integrals implemented with PyTorch tensor operations.

All coordinates are world/LPS millimetres. CT values are attenuation in mm^-1.
Camera matrices map camera to world. Pixel centres are (column+0.5, row+0.5).
Inputs must already have the documented shapes, dtype, and device.
"""

from math import ceil

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


class CameraPose(nn.Module):
    """Six-parameter local correction to fixed camera-to-world transforms.

    Input and output have shape (V,4,4). Rotation is an axis-angle vector in
    radians, translation is in mm. Corrections act in the initial camera frame,
    rotating about the source. Input matrices must be proper rigid transforms.
    """

    def __init__(self, world_from_camera: Tensor) -> None:
        super().__init__()
        assert world_from_camera.ndim == 3 and world_from_camera.shape[1:] == (4, 4)
        self.register_buffer("base", world_from_camera.detach().clone())
        views = world_from_camera.shape[0]
        self.rotation = nn.Parameter(world_from_camera.new_zeros(views, 3))
        self.translation = nn.Parameter(world_from_camera.new_zeros(views, 3))

    def forward(self) -> Tensor:
        x, y, z = self.rotation.unbind(-1)
        zero = torch.zeros_like(x)
        row_x = torch.stack((zero, -z, y), dim=-1)
        row_y = torch.stack((z, zero, -x), dim=-1)
        row_z = torch.stack((-y, x, zero), dim=-1)
        skew = torch.stack((row_x, row_y, row_z), dim=-2)
        rotation = torch.linalg.matrix_exp(skew)

        upper = torch.cat((rotation, self.translation.unsqueeze(-1)), dim=-1)
        correction = torch.cat((upper, self.base[:, 3:4, :]), dim=-2)
        return self.base @ correction


class TorchProjector(nn.Module):
    """Fixed-step ray integration matching the legacy CUDA sampling convention.

    Input shapes: volume (V,C,D,H,W), world_from_camera (V,4,4), intrinsics
    (V,3,3). Output: (V,C,Hdet,Wdet). Expand a shared volume or intrinsics at
    the call site. Inputs and buffers must share floating dtype and device.

    Rays integrate through the voxel-support box [-0.5, size-0.5] in front of
    the source. Boundary values extend from voxel centres to voxel faces.
    Sample at entry + n * step_mm for ceil(ray_length / step_mm) steps,
    then multiply the sum by step_mm, including a full final step as in CUDA.
    Nearest-voxel gather is the default. Select interpolation="linear" explicitly
    for camera-pose gradients; nearest sampling differentiates CT values only.
    Directions must be orthonormal. The maximum source-to-sample distance must
    match the legacy projector's max_ray_length argument.

    Checkpointing recomputes each ray chunk during backward instead of retaining
    all sampling grids. This computes line integrals, without spectrum/noise/
    scatter. torch.compile is optional; there is no automatic backend fallback.
    """

    def __init__(
        self,
        volume_shape: tuple[int, int, int],
        detector_shape: tuple[int, int],
        *,
        spacing_xyz: Tensor,
        origin_lps: Tensor,
        direction_lps: Tensor,
        step_mm: float = 0.1,
        max_ray_length_mm: float = 1000.0,
        interpolation: str = "nearest",
        ray_chunk_size: int = 4096,
        checkpoint_chunks: bool = True,
    ) -> None:
        super().__init__()
        assert len(volume_shape) == 3 and min(volume_shape) > 0
        assert len(detector_shape) == 2 and min(detector_shape) > 0
        assert spacing_xyz.shape == (3,) and (spacing_xyz > 0).all()
        assert origin_lps.shape == (3,) and direction_lps.shape == (3, 3)
        assert step_mm > 0 and ray_chunk_size > 0 and max_ray_length_mm > 0
        assert interpolation in ("nearest", "linear")

        self.volume_shape = volume_shape
        self.detector_shape = detector_shape
        self.ray_chunk_size = ray_chunk_size
        self.checkpoint_chunks = checkpoint_chunks
        self.step_mm = step_mm
        self.max_ray_length_mm = max_ray_length_mm
        self.interpolation = interpolation
        size_xyz = spacing_xyz.new_tensor(tuple(reversed(volume_shape)))
        diagonal_mm = torch.linalg.vector_norm(size_xyz * spacing_xyz).item()
        self.samples_per_ray = ceil(min(diagonal_mm, max_ray_length_mm) / step_mm) + 1

        world_to_index = torch.diag(1 / spacing_xyz) @ direction_lps.T
        self.register_buffer("world_to_index", world_to_index.detach().clone())
        self.register_buffer("origin_lps", origin_lps.detach().clone())
        self.register_buffer("size_xyz", size_xyz)

        tensor_options = {"dtype": spacing_xyz.dtype, "device": spacing_xyz.device}
        self.register_buffer(
            "sample_number", torch.arange(self.samples_per_ray, **tensor_options)
        )
        rows = torch.arange(detector_shape[0], **tensor_options) + 0.5
        columns = torch.arange(detector_shape[1], **tensor_options) + 0.5
        row, col = torch.meshgrid(rows, columns, indexing="ij")
        pixels = torch.stack((col, row, torch.ones_like(row)), dim=-1)
        self.register_buffer("pixels", pixels.reshape(-1, 3))

    def _rays(
        self, world_from_camera: Tensor, intrinsics: Tensor
    ) -> tuple[Tensor, Tensor]:
        ray_transform = world_from_camera[:, :3, :3] @ torch.linalg.inv(intrinsics)
        world_rays = self.pixels @ ray_transform.transpose(-1, -2)
        world_rays = F.normalize(world_rays, dim=-1)
        source = world_from_camera[:, :3, 3]
        return source, world_rays

    def _ray_bounds(
        self, source_index: Tensor, direction_index: Tensor
    ) -> tuple[Tensor, Tensor]:
        # Parallel rays impose no interval constraint unless outside the box.
        parallel = direction_index == 0
        denominator = torch.where(parallel, 1.0, direction_index)
        near = (-0.5 - source_index[:, None, :]) / denominator
        far = (self.size_xyz - 0.5 - source_index[:, None, :]) / denominator
        entry_axes = torch.where(parallel, -torch.inf, torch.minimum(near, far))
        exit_axes = torch.where(parallel, torch.inf, torch.maximum(near, far))
        entry = entry_axes.amax(dim=-1).clamp_min(0)
        exit = exit_axes.amin(dim=-1).clamp_max(self.max_ray_length_mm)

        outside = (source_index < -0.5) | (source_index > self.size_xyz - 0.5)
        missed = (parallel & outside[:, None, :]).any(dim=-1) | (exit <= entry)
        length = torch.where(missed, 0.0, exit - entry)
        entry = torch.where(missed, 0.0, entry)
        return entry, length

    def _integrate(self, volume: Tensor, source: Tensor, rays: Tensor) -> Tensor:
        source_index = (source - self.origin_lps) @ self.world_to_index.T
        direction_index = rays @ self.world_to_index.T
        entry, length = self._ray_bounds(source_index, direction_index)
        sample_count = torch.ceil(length / self.step_mm)
        active = self.sample_number < sample_count[..., None]
        distance = entry[..., None] + self.sample_number * self.step_mm
        index = (
            source_index[:, None, None, :]
            + distance[..., None] * direction_index[:, :, None, :]
        )

        if self.interpolation == "nearest":
            sampled = self._gather_nearest(volume, index)
        else:
            grid = 2 * (index + 0.5) / self.size_xyz - 1
            sampled = F.grid_sample(
                volume,
                grid.unsqueeze(1),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            ).squeeze(2)
        return (sampled * active[:, None, :, :]).sum(dim=-1) * self.step_mm

    def _gather_nearest(self, volume: Tensor, index: Tensor) -> Tensor:
        # CUDA point textures select floor(index + 0.5), clamped at each edge.
        voxel = torch.floor(index + 0.5).clamp_min(0)
        voxel = torch.minimum(voxel, self.size_xyz - 1).long()
        x, y, z = voxel.unbind(dim=-1)
        depth, height, width = self.volume_shape
        flat_index = (z * height + y) * width + x
        views, channels = volume.shape[:2]
        gather_index = flat_index.flatten(1).unsqueeze(1).expand(-1, channels, -1)
        values = torch.gather(volume.flatten(2), dim=2, index=gather_index)
        return values.reshape(views, channels, *flat_index.shape[1:])

    def forward(
        self, volume: Tensor, world_from_camera: Tensor, intrinsics: Tensor
    ) -> Tensor:
        views = volume.shape[0]
        assert volume.ndim == 5 and volume.shape[2:] == self.volume_shape
        assert world_from_camera.shape == (views, 4, 4)
        assert intrinsics.shape == (views, 3, 3)

        source, rays = self._rays(world_from_camera, intrinsics)
        projections = []
        for ray_chunk in rays.split(self.ray_chunk_size, dim=1):
            if self.checkpoint_chunks and torch.is_grad_enabled():
                integral = checkpoint(
                    self._integrate, volume, source, ray_chunk, use_reentrant=False
                )
            else:
                integral = self._integrate(volume, source, ray_chunk)
            projections.append(integral)
        return torch.cat(projections, dim=-1).reshape(
            views, volume.shape[1], *self.detector_shape
        )
