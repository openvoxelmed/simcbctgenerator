"""Differentiable operations for world/LPS displacement fields.

Volumes use PyTorch's ``(N, C, D, H, W)`` layout. Displacement fields use
``(N, D, H, W, 3)`` with vector components ``(x, y, z)`` in world/LPS mm.
Sampling is pull-based: a displacement ``u`` samples the source at ``x + u(x)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


def _as_batch_field(field: Tensor) -> tuple[Tensor, bool]:
    if field.ndim == 4 and field.shape[-1] == 3:
        return field.unsqueeze(0), True
    if field.ndim == 5 and field.shape[-1] == 3:
        return field, False
    raise ValueError("field must have shape (D,H,W,3) or (N,D,H,W,3)")


def _spacing_tensor(spacing_xyz: Sequence[float] | Tensor, reference: Tensor) -> Tensor:
    spacing = torch.as_tensor(
        spacing_xyz, dtype=reference.dtype, device=reference.device
    )
    if (
        spacing.shape != (3,)
        or not torch.isfinite(spacing).all()
        or torch.any(spacing <= 0)
    ):
        raise ValueError("spacing_xyz must contain three positive values")
    return spacing


def _direction_tensor(
    direction: Sequence[Sequence[float]] | Tensor, reference: Tensor
) -> Tensor:
    matrix = torch.as_tensor(direction, dtype=reference.dtype, device=reference.device)
    if matrix.shape != (3, 3):
        raise ValueError("direction must have shape (3,3)")
    if not torch.isfinite(matrix).all() or torch.abs(torch.linalg.det(matrix)) < 1e-6:
        raise ValueError("direction must be invertible")
    return matrix


def identity_grid(
    spatial_shape: Sequence[int],
    *,
    dtype: torch.dtype,
    device: torch.device | str,
    batch_size: int = 1,
) -> Tensor:
    """Return an ``align_corners=True`` grid with layout ``(N,D,H,W,3)``."""
    if len(spatial_shape) != 3 or any(size < 1 for size in spatial_shape):
        raise ValueError("spatial_shape must contain positive (D,H,W) sizes")
    depth, height, width = spatial_shape
    z = (
        torch.linspace(-1, 1, depth, dtype=dtype, device=device)
        if depth > 1
        else torch.zeros(1, dtype=dtype, device=device)
    )
    y = (
        torch.linspace(-1, 1, height, dtype=dtype, device=device)
        if height > 1
        else torch.zeros(1, dtype=dtype, device=device)
    )
    x = (
        torch.linspace(-1, 1, width, dtype=dtype, device=device)
        if width > 1
        else torch.zeros(1, dtype=dtype, device=device)
    )
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    return (
        torch.stack((xx, yy, zz), dim=-1)
        .unsqueeze(0)
        .expand(batch_size, -1, -1, -1, -1)
    )


def displacement_to_sampling_grid(
    displacement_world: Tensor,
    spacing_xyz: Sequence[float] | Tensor,
    direction: Sequence[Sequence[float]] | Tensor,
) -> Tensor:
    """Convert a world-mm pull displacement to a PyTorch normalized grid."""
    field, _ = _as_batch_field(displacement_world)
    spacing = _spacing_tensor(spacing_xyz, field)
    direction_matrix = _direction_tensor(direction, field)

    # world = direction @ (voxel_xyz * spacing_xyz)
    voxel_displacement = (
        torch.matmul(field, torch.linalg.inv(direction_matrix).T) / spacing
    )
    depth, height, width = field.shape[1:4]
    denominators = field.new_tensor((width - 1, height - 1, depth - 1))
    scale = torch.where(denominators > 0, 2.0 / denominators.clamp_min(1), 0.0)
    return (
        identity_grid(
            (depth, height, width),
            dtype=field.dtype,
            device=field.device,
            batch_size=field.shape[0],
        )
        + voxel_displacement * scale
    )


def warp_volume(
    source: Tensor,
    displacement_world: Tensor,
    spacing_xyz: Sequence[float] | Tensor,
    direction: Sequence[Sequence[float]] | Tensor,
    *,
    mode: str = "bilinear",
    padding_mode: str = "border",
) -> Tensor:
    """Pull-resample ``source`` at ``x + displacement_world(x)``."""
    if source.ndim != 5:
        raise ValueError("source must have shape (N,C,D,H,W)")
    field, _ = _as_batch_field(displacement_world)
    if source.shape[0] != field.shape[0] or source.shape[2:] != field.shape[1:4]:
        raise ValueError("source and displacement batch/spatial shapes must match")
    grid = displacement_to_sampling_grid(field, spacing_xyz, direction)
    return F.grid_sample(
        source, grid, mode=mode, padding_mode=padding_mode, align_corners=True
    )


def sample_field(
    source_field: Tensor,
    displacement_world: Tensor,
    spacing_xyz: Sequence[float] | Tensor,
    direction: Sequence[Sequence[float]] | Tensor,
    *,
    padding_mode: str = "border",
) -> Tensor:
    """Sample a world-mm vector field at ``x + displacement_world(x)``."""
    source, squeeze_source = _as_batch_field(source_field)
    displacement, _ = _as_batch_field(displacement_world)
    if source.shape != displacement.shape:
        raise ValueError("source_field and displacement_world shapes must match")
    sampled = warp_volume(
        source.movedim(-1, 1),
        displacement,
        spacing_xyz,
        direction,
        padding_mode=padding_mode,
    ).movedim(1, -1)
    return sampled.squeeze(0) if squeeze_source else sampled


def compose_displacements(
    first: Tensor,
    second: Tensor,
    spacing_xyz: Sequence[float] | Tensor,
    direction: Sequence[Sequence[float]] | Tensor,
) -> Tensor:
    """Compose forward fields as ``first(x) + second(x + first(x))``."""
    first_batch, squeeze = _as_batch_field(first)
    second_batch, _ = _as_batch_field(second)
    if first_batch.shape != second_batch.shape:
        raise ValueError("first and second fields must have the same shape")
    result = first_batch + sample_field(
        second_batch, first_batch, spacing_xyz, direction
    )
    return result.squeeze(0) if squeeze else result


def invert_displacement(
    forward_world: Tensor,
    spacing_xyz: Sequence[float] | Tensor,
    direction: Sequence[Sequence[float]] | Tensor,
    *,
    iterations: int = 20,
) -> Tensor:
    """Approximate a forward field's inverse for pull warping.

    Solve ``v(y) = -u(y + v(y))`` with differentiable fixed-point iterations.
    Convergence requires a contractive displacement (gradient norm below one);
    this does not repair folds. Border extension is used outside the field.
    Check ``compose_displacements(inverse, forward, ...)`` for residual error.
    Memory during backpropagation grows with the iteration count.
    """
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    forward, squeeze = _as_batch_field(forward_world)
    inverse = -forward
    for _ in range(iterations):
        inverse = -sample_field(forward, inverse, spacing_xyz, direction)
    return inverse.squeeze(0) if squeeze else inverse


def _finite_difference(values: Tensor, dimension: int, step: Tensor) -> Tensor:
    """Central differences internally and first-order differences at edges."""
    if values.shape[dimension] < 2:
        return torch.zeros_like(values)
    result = torch.empty_like(values)
    middle = [slice(None)] * values.ndim
    before = [slice(None)] * values.ndim
    after = [slice(None)] * values.ndim
    middle[dimension] = slice(1, -1)
    before[dimension] = slice(0, -2)
    after[dimension] = slice(2, None)
    result[tuple(middle)] = (values[tuple(after)] - values[tuple(before)]) / (2 * step)
    low = [slice(None)] * values.ndim
    low_next = [slice(None)] * values.ndim
    low[dimension] = 0
    low_next[dimension] = 1
    result[tuple(low)] = (values[tuple(low_next)] - values[tuple(low)]) / step
    high = [slice(None)] * values.ndim
    high_prev = [slice(None)] * values.ndim
    high[dimension] = -1
    high_prev[dimension] = -2
    result[tuple(high)] = (values[tuple(high)] - values[tuple(high_prev)]) / step
    return result


def displacement_gradient(
    displacement_world: Tensor,
    spacing_xyz: Sequence[float] | Tensor,
    direction: Sequence[Sequence[float]] | Tensor,
) -> Tensor:
    """Return ``du_i/dx_j`` in world coordinates, shape ``(...,3,3)``."""
    field, squeeze = _as_batch_field(displacement_world)
    spacing = _spacing_tensor(spacing_xyz, field)
    direction_matrix = _direction_tensor(direction, field)
    # Array dimensions (W,H,D) correspond to image physical axes (x,y,z).
    derivatives = torch.stack(
        (
            _finite_difference(field, 3, spacing[0]),
            _finite_difference(field, 2, spacing[1]),
            _finite_difference(field, 1, spacing[2]),
        ),
        dim=-1,
    )
    gradient_world = torch.matmul(derivatives, torch.linalg.inv(direction_matrix))
    return gradient_world.squeeze(0) if squeeze else gradient_world


def jacobian_determinant(
    displacement_world: Tensor,
    spacing_xyz: Sequence[float] | Tensor,
    direction: Sequence[Sequence[float]] | Tensor,
) -> Tensor:
    """Compute ``det(I + du/dx)`` for a world/LPS displacement field."""
    gradient = displacement_gradient(displacement_world, spacing_xyz, direction)
    identity = torch.eye(3, dtype=gradient.dtype, device=gradient.device)
    return torch.linalg.det(gradient + identity)


def smoothness_energy(
    displacement_world: Tensor,
    spacing_xyz: Sequence[float] | Tensor,
    direction: Sequence[Sequence[float]] | Tensor,
) -> Tensor:
    """Mean squared first spatial derivative in physical coordinates."""
    return (
        displacement_gradient(displacement_world, spacing_xyz, direction)
        .square()
        .mean()
    )


def bending_energy(
    displacement_world: Tensor,
    spacing_xyz: Sequence[float] | Tensor,
    direction: Sequence[Sequence[float]] | Tensor,
) -> Tensor:
    """Mean squared second spatial derivative in physical coordinates."""
    gradient = displacement_gradient(displacement_world, spacing_xyz, direction)
    # Treat each first-derivative entry as a channel and differentiate again.
    field, squeeze = _as_batch_field(displacement_world)
    spacing = _spacing_tensor(spacing_xyz, field)
    if squeeze:
        gradient = gradient.unsqueeze(0)
    second = torch.stack(
        (
            _finite_difference(gradient, 3, spacing[0]),
            _finite_difference(gradient, 2, spacing[1]),
            _finite_difference(gradient, 1, spacing[2]),
        ),
        dim=-1,
    )
    return second.square().mean()
