"""Anatomy-conditioned differentiable thorax/abdomen motion model.

Fixed geometry is prepared outside autograd. The module only optimizes smooth,
continuous parameters and returns final forward fields from a reference phase.
All returned vectors are ``(x, y, z)`` in world/LPS millimetres.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from math import isfinite, pi

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _inverse_softplus(value: float) -> float:
    value_tensor = torch.tensor(max(value - 1e-4, 1e-6), dtype=torch.float64)
    return float(value_tensor + torch.log(-torch.expm1(-value_tensor)))


def _validate_scalar_field(name: str, tensor: Tensor, shape: torch.Size) -> Tensor:
    result = torch.as_tensor(tensor, dtype=torch.float32)
    if result.shape != shape:
        raise ValueError(
            f"{name} must have shape {tuple(shape)}, got {tuple(result.shape)}"
        )
    if not torch.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return result


@dataclass(frozen=True)
class FixedMotionGeometry:
    """Anatomical inputs computed once outside autograd.

    Direction bases have shape ``(D,H,W,3)`` and are dimensionless. Signed
    distances are in mm and positive inside their corresponding masks.
    ``inferior_coordinate_mm`` increases toward the inferior/pelvic end.
    """

    lung_basis: Tensor
    heart_basis: Tensor
    abdomen_basis: Tensor
    lung_signed_distance: Tensor
    heart_signed_distance: Tensor
    abdomen_signed_distance: Tensor
    bone_signed_distance: Tensor
    inferior_coordinate_mm: Tensor
    spacing_xyz: Tensor
    direction_lps: Tensor

    def __post_init__(self) -> None:
        lung_basis = torch.as_tensor(self.lung_basis, dtype=torch.float32)
        if lung_basis.ndim != 4 or lung_basis.shape[-1] != 3:
            raise ValueError("lung_basis must have shape (D,H,W,3)")
        shape = lung_basis.shape[:3]
        vector_fields = {
            "lung_basis": lung_basis,
            "heart_basis": self.heart_basis,
            "abdomen_basis": self.abdomen_basis,
        }
        for name, value in vector_fields.items():
            tensor = torch.as_tensor(value, dtype=torch.float32)
            if tensor.shape != lung_basis.shape:
                raise ValueError(f"{name} must have shape {tuple(lung_basis.shape)}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{name} contains non-finite values")
            object.__setattr__(self, name, tensor)
        scalar_fields = {
            "lung_signed_distance": self.lung_signed_distance,
            "heart_signed_distance": self.heart_signed_distance,
            "abdomen_signed_distance": self.abdomen_signed_distance,
            "bone_signed_distance": self.bone_signed_distance,
            "inferior_coordinate_mm": self.inferior_coordinate_mm,
        }
        for name, value in scalar_fields.items():
            object.__setattr__(self, name, _validate_scalar_field(name, value, shape))
        spacing = torch.as_tensor(self.spacing_xyz, dtype=torch.float32)
        direction = torch.as_tensor(self.direction_lps, dtype=torch.float32)
        if (
            spacing.shape != (3,)
            or not torch.isfinite(spacing).all()
            or torch.any(spacing <= 0)
        ):
            raise ValueError("spacing_xyz must contain three positive values")
        if direction.shape != (3, 3):
            raise ValueError("direction_lps must have shape (3,3)")
        if not torch.allclose(
            direction.T @ direction, torch.eye(3, device=direction.device), atol=1e-4
        ):
            raise ValueError("direction_lps must be orthonormal")
        object.__setattr__(self, "spacing_xyz", spacing)
        object.__setattr__(self, "direction_lps", direction)

    @property
    def spatial_shape(self) -> torch.Size:
        return self.lung_basis.shape[:3]

    @classmethod
    def from_legacy_voxel_bases(
        cls,
        *,
        lung_basis: Tensor,
        heart_basis: Tensor,
        abdomen_basis: Tensor,
        lung_reference_amplitude_mm: float,
        heart_reference_amplitude_mm: float,
        abdomen_reference_amplitude_mm: float,
        spacing_xyz: Tensor,
        direction_lps: Tensor,
        lung_signed_distance: Tensor,
        heart_signed_distance: Tensor,
        abdomen_signed_distance: Tensor,
        bone_signed_distance: Tensor,
        inferior_coordinate_mm: Tensor,
    ) -> "FixedMotionGeometry":
        """Convert legacy voxel fields into displacement-per-mm world bases.

        Each input must be the legacy field at its corresponding known
        reference amplitude. Explicit amplitudes prevent silently mixing the
        legacy voxel convention with the new world-mm convention.
        """
        spacing = torch.as_tensor(spacing_xyz, dtype=torch.float32)
        direction = torch.as_tensor(direction_lps, dtype=torch.float32)

        def to_world(field: Tensor, reference_amplitude_mm: float) -> Tensor:
            if not isfinite(reference_amplitude_mm) or reference_amplitude_mm <= 0:
                raise ValueError("legacy reference amplitudes must be positive")
            scaled = torch.as_tensor(field, dtype=torch.float32) * spacing
            return torch.matmul(scaled, direction.T) / reference_amplitude_mm

        return cls(
            lung_basis=to_world(lung_basis, lung_reference_amplitude_mm),
            heart_basis=to_world(heart_basis, heart_reference_amplitude_mm),
            abdomen_basis=to_world(abdomen_basis, abdomen_reference_amplitude_mm),
            lung_signed_distance=lung_signed_distance,
            heart_signed_distance=heart_signed_distance,
            abdomen_signed_distance=abdomen_signed_distance,
            bone_signed_distance=bone_signed_distance,
            inferior_coordinate_mm=inferior_coordinate_mm,
            spacing_xyz=spacing,
            direction_lps=direction,
        )


def preprocess_fixed_geometry(
    volume: object,
    masks: Mapping[str, object],
    *,
    lung_basis: Tensor,
    heart_basis: Tensor,
    abdomen_basis: Tensor | None = None,
) -> FixedMotionGeometry:
    """Build fixed tensors from SimpleITK masks and propagated world bases.

    Morphology and legacy propagation remain outside autograd. The supplied
    bases must already be dimensionless world/LPS displacement-per-mm fields;
    use :meth:`FixedMotionGeometry.from_legacy_voxel_bases` at the legacy
    voxel-vector boundary.

    For thorax-only inputs, omit ``abdomen_basis`` and the bowel mask, then
    construct the model with ``enable_abdomen=False``. Abdomen tensors are
    inactive placeholders in that mode; no bowel anatomy is inferred.
    """
    import SimpleITK as sitk

    required = {"lung", "spine", "heart", "aorta"}
    if abdomen_basis is not None:
        required.add("bowel")
    missing = required - set(masks)
    if missing:
        raise KeyError(f"masks is missing required keys: {sorted(missing)}")
    if not isinstance(volume, sitk.Image):
        raise TypeError("volume must be a SimpleITK Image")

    def validate_image(name: str, image: object) -> sitk.Image:
        if not isinstance(image, sitk.Image):
            raise TypeError(f"mask {name!r} must be a SimpleITK Image")
        if (
            image.GetSize() != volume.GetSize()
            or image.GetSpacing() != volume.GetSpacing()
            or image.GetOrigin() != volume.GetOrigin()
            or image.GetDirection() != volume.GetDirection()
        ):
            raise ValueError(f"mask {name!r} does not share the volume geometry")
        return sitk.Cast(image > 0, sitk.sitkUInt8)

    binary_masks = {name: validate_image(name, masks[name]) for name in required}

    def signed_distance(image: sitk.Image) -> Tensor:
        distance = sitk.SignedMaurerDistanceMap(
            image,
            insideIsPositive=True,
            squaredDistance=False,
            useImageSpacing=True,
        )
        return torch.from_numpy(sitk.GetArrayFromImage(distance).astype("float32"))

    heart_mask = binary_masks["heart"] | binary_masks["aorta"]
    lung_array = torch.from_numpy(
        sitk.GetArrayFromImage(binary_masks["lung"]).astype("bool")
    )
    if not torch.any(lung_array):
        raise ValueError("lung mask must be non-empty")

    width, height, depth = volume.GetSize()
    z, y, x = torch.meshgrid(
        torch.arange(depth, dtype=torch.float32),
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    spacing = torch.tensor(volume.GetSpacing(), dtype=torch.float32)
    direction = torch.tensor(volume.GetDirection(), dtype=torch.float32).reshape(3, 3)
    origin = torch.tensor(volume.GetOrigin(), dtype=torch.float32)
    image_xyz = torch.stack((x, y, z), dim=-1) * spacing
    world = torch.matmul(image_xyz, direction.T) + origin
    inferior = -world[..., 2]
    transition_center = inferior[lung_array].max()
    abdomen_distance = -torch.ones_like(inferior)
    if abdomen_basis is not None:
        abdomen_array = torch.from_numpy(
            sitk.GetArrayFromImage(binary_masks["bowel"]).astype("bool")
        )
        if not torch.any(abdomen_array):
            raise ValueError("bowel mask must be non-empty")
        transition_center = (transition_center + inferior[abdomen_array].min()) / 2
        abdomen_distance = signed_distance(binary_masks["bowel"])
    else:
        abdomen_basis = torch.zeros_like(torch.as_tensor(lung_basis))

    return FixedMotionGeometry(
        lung_basis=lung_basis,
        heart_basis=heart_basis,
        abdomen_basis=abdomen_basis,
        lung_signed_distance=signed_distance(binary_masks["lung"]),
        heart_signed_distance=signed_distance(heart_mask),
        abdomen_signed_distance=abdomen_distance,
        bone_signed_distance=signed_distance(binary_masks["spine"]),
        inferior_coordinate_mm=inferior - transition_center,
        spacing_xyz=spacing,
        direction_lps=direction,
    )


@dataclass(frozen=True)
class MotionModelInitialValues:
    """Physical initial values for the continuous parameters."""

    lr_amplitude_mm: float = 2.0
    ap_amplitude_mm: float = 4.0
    si_amplitude_mm: float = 10.0
    abdomen_amplitude_mm: float = 5.0
    heart_amplitude_mm: float = 1.0
    lung_support_mm: float = 2.0
    lung_blend_mm: float = 10.0
    bone_blend_mm: float = 10.0
    heart_blend_mm: float = 5.0
    abdomen_support_mm: float = 5.0
    transition_width_mm: float = 15.0
    inhale_exponent: float = 1.0
    exhale_exponent: float = 1.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if (
                not isfinite(value)
                or value < 0
                or (not field.name.endswith("amplitude_mm") and value == 0)
            ):
                raise ValueError(
                    f"{field.name} must be finite and positive (amplitudes may be zero)"
                )


class DifferentiableThoraxAbdomenMotion(nn.Module):
    """Low-dimensional differentiable model over fixed anatomical bases.

    ``forward(phases)`` accepts phase fractions in ``[0,1)``. A scalar returns
    ``(D,H,W,3)``; a one-dimensional tensor returns ``(P,D,H,W,3)``. Each field
    is the final forward displacement from ``reference_phase`` to that phase.
    Set ``enable_abdomen=False`` for thorax-only scans: abdominal motion and
    the thorax/abdomen transition are disabled, and their parameters frozen.
    """

    AMPLITUDE_PARAMETERS = (
        "raw_lr_amplitude",
        "raw_ap_amplitude",
        "raw_si_amplitude",
        "raw_abdomen_amplitude",
        "raw_heart_amplitude",
    )
    TEMPORAL_PARAMETERS = (
        "raw_global_phase",
        "raw_abdomen_phase",
        "raw_inhale_exponent",
        "raw_exhale_exponent",
    )
    SPATIAL_PARAMETERS = (
        "raw_lung_trend",
        "raw_lung_support",
        "raw_lung_blend",
        "raw_bone_blend",
        "raw_abdomen_direction",
        "raw_abdomen_support",
        "raw_transition_offset",
        "raw_transition_width",
        "raw_heart_blend",
    )

    def __init__(
        self,
        geometry: FixedMotionGeometry,
        *,
        reference_phase: float = 0.5,
        initial: MotionModelInitialValues | None = None,
        enable_heart: bool = True,
        enable_abdomen: bool = True,
    ) -> None:
        super().__init__()
        if not 0 <= reference_phase < 1:
            raise ValueError("reference_phase must be in [0,1)")
        initial = initial or MotionModelInitialValues()
        self.reference_phase = float(reference_phase)
        self.enable_heart = enable_heart
        self.enable_abdomen = enable_abdomen

        for name in (
            "lung_basis",
            "heart_basis",
            "abdomen_basis",
            "lung_signed_distance",
            "heart_signed_distance",
            "abdomen_signed_distance",
            "bone_signed_distance",
            "inferior_coordinate_mm",
            "spacing_xyz",
            "direction_lps",
        ):
            self.register_buffer(
                name,
                getattr(geometry, name).detach().to(geometry.lung_basis.device).clone(),
            )

        self.raw_lr_amplitude = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.lr_amplitude_mm))
        )
        self.raw_ap_amplitude = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.ap_amplitude_mm))
        )
        self.raw_si_amplitude = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.si_amplitude_mm))
        )
        self.raw_abdomen_amplitude = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.abdomen_amplitude_mm))
        )
        self.raw_heart_amplitude = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.heart_amplitude_mm))
        )
        self.raw_lung_support = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.lung_support_mm))
        )
        self.raw_lung_blend = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.lung_blend_mm))
        )
        self.raw_bone_blend = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.bone_blend_mm))
        )
        self.raw_heart_blend = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.heart_blend_mm))
        )
        self.raw_abdomen_support = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.abdomen_support_mm))
        )
        self.raw_transition_width = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.transition_width_mm))
        )
        self.raw_inhale_exponent = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.inhale_exponent))
        )
        self.raw_exhale_exponent = nn.Parameter(
            torch.tensor(_inverse_softplus(initial.exhale_exponent))
        )

        self.raw_lung_trend = nn.Parameter(torch.zeros(3))
        self.raw_abdomen_direction = nn.Parameter(torch.zeros(3))
        self.raw_transition_offset = nn.Parameter(torch.tensor(0.0))
        self.raw_global_phase = nn.Parameter(torch.tensor(0.0))
        self.raw_abdomen_phase = nn.Parameter(torch.tensor(0.0))
        if not enable_heart:
            self.raw_heart_amplitude.requires_grad_(False)
            self.raw_heart_blend.requires_grad_(False)
        if not enable_abdomen:
            for name in (
                "raw_abdomen_amplitude",
                "raw_abdomen_direction",
                "raw_abdomen_support",
                "raw_abdomen_phase",
                "raw_transition_offset",
                "raw_transition_width",
            ):
                getattr(self, name).requires_grad_(False)
        self.to(device=self.lung_basis.device, dtype=self.lung_basis.dtype)

    @staticmethod
    def _positive(raw: Tensor, minimum: float = 1e-4) -> Tensor:
        return F.softplus(raw) + minimum

    @staticmethod
    def _normalize(vector: Tensor) -> Tensor:
        return vector / torch.linalg.vector_norm(
            vector, dim=-1, keepdim=True
        ).clamp_min(1e-6)

    def _temporal_state(self, phases: Tensor) -> Tensor:
        phase_shift = 0.5 * torch.tanh(self.raw_global_phase)
        angle = 2 * pi * (phases + phase_shift)
        sine = torch.sin(angle)
        # cos(angle)>0 is the increasing/inhale branch. The smooth gate keeps
        # the curve differentiable around extrema.
        inhale_weight = torch.sigmoid(12.0 * torch.cos(angle))
        exponent = inhale_weight * self._positive(self.raw_inhale_exponent) + (
            1 - inhale_weight
        ) * self._positive(self.raw_exhale_exponent)
        return sine * (sine.abs() + 1e-6).pow(exponent - 1)

    def _relative_state(
        self, phases: Tensor, phase_offset: Tensor | float = 0.0
    ) -> Tensor:
        offset = torch.as_tensor(phase_offset, dtype=phases.dtype, device=phases.device)
        reference = phases.new_tensor(self.reference_phase)
        return self._temporal_state(phases + offset) - self._temporal_state(
            reference + offset
        )

    def spatial_bases(self) -> dict[str, Tensor]:
        """Build the five anatomy-conditioned bases in world/LPS coordinates."""
        lung_blend = self._positive(self.raw_lung_blend)
        lung_support = torch.sigmoid(
            (self.lung_signed_distance + self._positive(self.raw_lung_support))
            / lung_blend
        )
        bone_gate = torch.sigmoid(
            -self.bone_signed_distance / self._positive(self.raw_bone_blend)
        )

        transition_range = self.inferior_coordinate_mm.abs().amax().clamp_min(1.0)
        transition_offset = transition_range * torch.tanh(self.raw_transition_offset)
        abdomen_gate = torch.sigmoid(
            (self.inferior_coordinate_mm - transition_offset)
            / self._positive(self.raw_transition_width)
        )
        if not self.enable_abdomen:
            abdomen_gate = torch.zeros_like(abdomen_gate)
        thorax_gate = 1 - abdomen_gate

        trend = torch.tanh(self.raw_lung_trend)
        lung_pattern = (self.lung_basis + trend) * (
            lung_support * thorax_gate * bone_gate
        )[..., None]
        component_axes = torch.eye(
            3, dtype=lung_pattern.dtype, device=lung_pattern.device
        )
        lung_lr = lung_pattern[..., 0, None] * component_axes[0]
        lung_ap = lung_pattern[..., 1, None] * component_axes[1]
        lung_si = lung_pattern[..., 2, None] * component_axes[2]

        abdomen_magnitude = torch.linalg.vector_norm(
            self.abdomen_basis, dim=-1, keepdim=True
        )
        fixed_abdomen_direction = self._normalize(self.abdomen_basis)
        abdomen_direction = self._normalize(
            fixed_abdomen_direction + 0.5 * torch.tanh(self.raw_abdomen_direction)
        )
        abdomen_support = torch.sigmoid(
            (self.abdomen_signed_distance + self._positive(self.raw_abdomen_support))
            / self._positive(self.raw_transition_width)
        )
        abdomen = (
            abdomen_magnitude
            * abdomen_direction
            * (abdomen_support * abdomen_gate * bone_gate)[..., None]
        )

        heart_support = torch.sigmoid(
            (self.heart_signed_distance + self._positive(self.raw_heart_blend))
            / self._positive(self.raw_heart_blend)
        )
        heart = self.heart_basis * (heart_support * thorax_gate * bone_gate)[..., None]
        return {
            "lr": lung_lr,
            "ap": lung_ap,
            "si": lung_si,
            "abdomen": abdomen,
            "heart": heart,
        }

    def forward(self, phases: Tensor | float) -> Tensor:
        phase_tensor = torch.as_tensor(
            phases, dtype=self.lung_basis.dtype, device=self.lung_basis.device
        )
        scalar = phase_tensor.ndim == 0
        if scalar:
            phase_tensor = phase_tensor[None]
        if phase_tensor.ndim != 1:
            raise ValueError("phases must be a scalar or one-dimensional tensor")
        if phase_tensor.numel() == 0 or not torch.isfinite(phase_tensor).all():
            raise ValueError("phases must be non-empty and finite")

        state = self._relative_state(phase_tensor)
        abdomen_phase = 0.5 * torch.tanh(self.raw_abdomen_phase)
        abdomen_state = self._relative_state(phase_tensor, abdomen_phase)
        bases = self.spatial_bases()
        lung = (
            self._positive(self.raw_lr_amplitude) * bases["lr"]
            + self._positive(self.raw_ap_amplitude) * bases["ap"]
            + self._positive(self.raw_si_amplitude) * bases["si"]
        )
        heart_scale = (
            self._positive(self.raw_heart_amplitude)
            if self.enable_heart
            else lung.new_zeros(())
        )
        thorax = lung + heart_scale * bases["heart"]
        field = (
            state[:, None, None, None, None] * thorax[None]
            + abdomen_state[:, None, None, None, None]
            * self._positive(self.raw_abdomen_amplitude)
            * bases["abdomen"][None]
        )
        return field[0] if scalar else field

    def warp(
        self,
        reference_volume: Tensor,
        phases: Tensor | float,
        *,
        inverse_iterations: int = 20,
        padding_mode: str = "border",
    ) -> Tensor:
        """Deform a reference CT into target phases, retaining gradients.

        Input is ``(1,C,D,H,W)`` or ``(P,C,D,H,W)``; output is always
        ``(P,C,D,H,W)`` (P=1 for a scalar phase). Forward fields are inverted
        by fixed-point iteration before pull sampling. This assumes smooth,
        sufficiently small displacement gradients; folding is not prevented.
        """
        from .field_operations import invert_displacement, warp_volume

        forward = self(phases)
        if forward.ndim == 4:
            forward = forward.unsqueeze(0)
        if reference_volume.ndim != 5:
            raise ValueError("reference_volume must have shape (N,C,D,H,W)")
        if reference_volume.shape[0] == 1:
            reference_volume = reference_volume.expand(forward.shape[0], -1, -1, -1, -1)
        pull = invert_displacement(
            forward, self.spacing_xyz, self.direction_lps, iterations=inverse_iterations
        )
        return warp_volume(
            reference_volume,
            pull,
            self.spacing_xyz,
            self.direction_lps,
            padding_mode=padding_mode,
        )

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return parameter groups used by staged fitting."""
        temporal = [getattr(self, name) for name in self.TEMPORAL_PARAMETERS]
        amplitudes = [getattr(self, name) for name in self.AMPLITUDE_PARAMETERS]
        spatial = [getattr(self, name) for name in self.SPATIAL_PARAMETERS]
        return {"temporal": temporal, "amplitudes": amplitudes, "spatial": spatial}

    def physical_parameters(self) -> dict[str, Tensor]:
        """Return transformed, interpretable scalar/vector parameters."""
        transition_range = self.inferior_coordinate_mm.abs().amax().clamp_min(1.0)
        return {
            "lr_amplitude_mm": self._positive(self.raw_lr_amplitude),
            "ap_amplitude_mm": self._positive(self.raw_ap_amplitude),
            "si_amplitude_mm": self._positive(self.raw_si_amplitude),
            "abdomen_amplitude_mm": self._positive(self.raw_abdomen_amplitude),
            "heart_amplitude_mm": self._positive(self.raw_heart_amplitude),
            "lung_trend": torch.tanh(self.raw_lung_trend),
            "lung_support_mm": self._positive(self.raw_lung_support),
            "lung_blend_mm": self._positive(self.raw_lung_blend),
            "bone_blend_mm": self._positive(self.raw_bone_blend),
            "abdomen_direction_delta": 0.5 * torch.tanh(self.raw_abdomen_direction),
            "abdomen_support_mm": self._positive(self.raw_abdomen_support),
            "transition_offset_mm": transition_range
            * torch.tanh(self.raw_transition_offset),
            "transition_width_mm": self._positive(self.raw_transition_width),
            "global_phase_cycles": 0.5 * torch.tanh(self.raw_global_phase),
            "abdomen_phase_cycles": 0.5 * torch.tanh(self.raw_abdomen_phase),
            "heart_blend_mm": self._positive(self.raw_heart_blend),
            "inhale_exponent": self._positive(self.raw_inhale_exponent),
            "exhale_exponent": self._positive(self.raw_exhale_exponent),
        }
