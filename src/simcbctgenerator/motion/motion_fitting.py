"""Joint patient fitting for differentiable respiratory motion fields."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from simcbctgenerator.motion.differentiable_motion import (
    DifferentiableThoraxAbdomenMotion,
)
from simcbctgenerator.motion.differentiable_pelvis import DifferentiablePelvisMotion
from simcbctgenerator.motion.field_operations import (
    bending_energy,
    jacobian_determinant,
)

MotionModel = DifferentiableThoraxAbdomenMotion | DifferentiablePelvisMotion


def _reference_tensor(model: MotionModel) -> Tensor:
    return model.motion_basis if isinstance(model, DifferentiablePelvisMotion) else model.lung_basis


def _model_settings(model: MotionModel) -> dict:
    if isinstance(model, DifferentiablePelvisMotion):
        return model.get_extra_state()
    return dict(reference_phase=model.reference_phase, enable_heart=model.enable_heart,
                enable_abdomen=model.enable_abdomen)


@dataclass(frozen=True)
class MotionLossWeights:
    vector: float = 1.0
    region: float = 1.0
    jacobian: float = 0.1
    smoothness: float = 0.01
    folding: float = 10.0
    prior: float = 1e-4


@dataclass(frozen=True)
class MotionFitConfig:
    """Optimizer and robust-loss settings for one patient."""

    adam_steps_per_stage: tuple[int, int, int] = (150, 150, 200)
    adam_learning_rate: float = 2e-2
    lbfgs_steps: int = 50
    robust_epsilon_mm: float = 0.25
    jacobian_epsilon: float = 1e-4
    fold_margin: float = 0.05
    weights: MotionLossWeights = MotionLossWeights()


@dataclass
class MotionFitResult:
    losses: list[dict[str, float | str]]
    physical_parameters: dict[str, Tensor]
    predicted_fields: Tensor


def anatomical_region_masks(
    model: MotionModel,
    *,
    shell_width_mm: float = 5.0,
    diaphragm_width_mm: float = 10.0,
) -> dict[str, Tensor]:
    """Construct lung subregions or pelvis surrogate/fixed regions."""
    if shell_width_mm <= 0 or diaphragm_width_mm <= 0:
        raise ValueError("region widths must be positive")
    if isinstance(model, DifferentiablePelvisMotion):
        inside = model.surrogate_signed_distance >= 0
        return dict(
            whole_surrogate=inside,
            shell=inside & (model.surrogate_signed_distance <= shell_width_mm),
            core=model.surrogate_signed_distance > shell_width_mm,
            fixed=model.no_deformation_signed_distance >= 0,
        )
    lung = model.lung_signed_distance >= 0
    if not torch.any(lung):
        raise ValueError("lung_signed_distance does not contain an interior")

    depth, height, width = lung.shape
    z, y, x = torch.meshgrid(
        torch.arange(depth, dtype=model.lung_basis.dtype, device=lung.device),
        torch.arange(height, dtype=model.lung_basis.dtype, device=lung.device),
        torch.arange(width, dtype=model.lung_basis.dtype, device=lung.device),
        indexing="ij",
    )
    image_xyz = torch.stack(
        (x * model.spacing_xyz[0], y * model.spacing_xyz[1], z * model.spacing_xyz[2]),
        dim=-1,
    )
    world_x = torch.matmul(image_xyz, model.direction_lps.T)[..., 0]
    lr_midpoint = world_x[lung].median()
    inferior = model.inferior_coordinate_mm
    inferior_values = inferior[lung]
    third_boundaries = torch.quantile(
        inferior_values, inferior_values.new_tensor((1 / 3, 2 / 3))
    )
    inferior_edge = inferior_values.max()
    return {
        "whole_lung": lung,
        "left_lung": lung & (world_x >= lr_midpoint),
        "right_lung": lung & (world_x < lr_midpoint),
        "superior_third": lung & (inferior <= third_boundaries[0]),
        "middle_third": lung
        & (inferior > third_boundaries[0])
        & (inferior <= third_boundaries[1]),
        "inferior_third": lung & (inferior > third_boundaries[1]),
        "diaphragm_band": lung & (inferior >= inferior_edge - diaphragm_width_mm),
        "shell": lung & (model.lung_signed_distance <= shell_width_mm),
        "core": lung & (model.lung_signed_distance > shell_width_mm),
    }


def _robust(value: Tensor, epsilon: float) -> Tensor:
    """Zero-based Charbonnier penalty."""
    return torch.sqrt(value.square() + epsilon**2) - epsilon


def _validate_inputs(
    model: MotionModel,
    phases: Tensor,
    targets: Tensor,
    regions: Mapping[str, Tensor] | None,
) -> None:
    if phases.ndim != 1 or phases.numel() == 0 or not torch.isfinite(phases).all():
        raise ValueError("phases must be non-empty, finite, and one-dimensional")
    expected = (phases.numel(), *_reference_tensor(model).shape)
    if targets.shape != expected:
        raise ValueError(
            f"target_fields must have shape {expected}, got {tuple(targets.shape)}"
        )
    if not torch.isfinite(targets).all():
        raise ValueError("target_fields contains non-finite values")
    if regions:
        spatial_shape = _reference_tensor(model).shape[:3]
        for name, mask in regions.items():
            if mask.shape != spatial_shape:
                raise ValueError(
                    f"region {name!r} must have shape {tuple(spatial_shape)}"
                )


def motion_loss(
    model: MotionModel,
    phases: Tensor,
    target_fields: Tensor,
    *,
    regions: Mapping[str, Tensor] | None = None,
    config: MotionFitConfig | None = None,
    prior_raw_parameters: Mapping[str, Tensor] | None = None,
) -> tuple[Tensor, dict[str, Tensor], Tensor]:
    """Compute the complete robust multi-phase fitting objective."""
    config = config or MotionFitConfig()
    phases = phases.to(_reference_tensor(model))
    targets = target_fields.to(_reference_tensor(model))
    _validate_inputs(model, phases, targets, regions)
    prediction = model(phases)
    residual = prediction - targets
    endpoint = torch.linalg.vector_norm(residual, dim=-1)
    vector_loss = _robust(endpoint, config.robust_epsilon_mm).mean()

    if regions:
        region_losses = []
        for mask in regions.values():
            weights = mask.to(device=endpoint.device, dtype=endpoint.dtype)
            if not torch.any(weights > 0):
                continue
            weights = weights / weights.sum().clamp_min(1)
            per_phase = (_robust(endpoint, config.robust_epsilon_mm) * weights).sum(
                dim=(1, 2, 3)
            )
            region_losses.append(per_phase.mean())
        region_loss = (
            torch.stack(region_losses).mean()
            if region_losses
            else endpoint.new_zeros(())
        )
    else:
        region_loss = endpoint.new_zeros(())

    predicted_jacobian = jacobian_determinant(
        prediction, model.spacing_xyz, model.direction_lps
    )
    with torch.no_grad():
        target_jacobian = jacobian_determinant(
            targets, model.spacing_xyz, model.direction_lps
        )
    safe_prediction = predicted_jacobian.clamp_min(config.jacobian_epsilon)
    safe_target = target_jacobian.clamp_min(config.jacobian_epsilon)
    log_jacobian_residual = torch.log(safe_prediction) - torch.log(safe_target)
    jacobian_loss = _robust(log_jacobian_residual, 0.05).mean()
    fold_mask = (
        model.surrogate_signed_distance >= 0 if isinstance(model, DifferentiablePelvisMotion)
        else (model.lung_signed_distance >= 0) | (model.abdomen_signed_distance >= 0)
    )
    fold_penalty = torch.relu(config.fold_margin - predicted_jacobian).square()
    folding_loss = (
        fold_penalty[..., fold_mask].mean()
        if torch.any(fold_mask)
        else fold_penalty.mean()
    )
    smoothness_loss = bending_energy(prediction, model.spacing_xyz, model.direction_lps)

    prior_loss = endpoint.new_zeros(())
    if prior_raw_parameters:
        terms = []
        for name, parameter in model.named_parameters():
            if name in prior_raw_parameters:
                terms.append((parameter - prior_raw_parameters[name]).square().mean())
        if terms:
            prior_loss = torch.stack(terms).mean()

    weights = config.weights
    total = (
        weights.vector * vector_loss
        + weights.region * region_loss
        + weights.jacobian * jacobian_loss
        + weights.smoothness * smoothness_loss
        + weights.folding * folding_loss
        + weights.prior * prior_loss
    )
    components = {
        "total": total,
        "vector": vector_loss,
        "region": region_loss,
        "jacobian": jacobian_loss,
        "smoothness": smoothness_loss,
        "folding": folding_loss,
        "prior": prior_loss,
    }
    return total, components, prediction


def _record(
    stage: str, step: int, components: Mapping[str, Tensor]
) -> dict[str, float | str]:
    return {
        "stage": stage,
        "step": float(step),
        **{name: float(value.detach()) for name, value in components.items()},
    }


def fit_patient_motion(
    model: MotionModel,
    phases: Tensor,
    target_fields: Tensor,
    *,
    regions: Mapping[str, Tensor] | None = None,
    config: MotionFitConfig | None = None,
) -> MotionFitResult:
    """Fit all supplied final reference-to-phase fields jointly.

    The three Adam stages optimize temporal/amplitude parameters, then all
    amplitudes, then spatial parameters. L-BFGS performs the final joint
    refinement. Targets must be final fields, never incremental registrations.
    """
    config = config or MotionFitConfig()
    phases = torch.as_tensor(
        phases, dtype=_reference_tensor(model).dtype, device=_reference_tensor(model).device
    )
    targets = torch.as_tensor(
        target_fields, dtype=_reference_tensor(model).dtype, device=_reference_tensor(model).device
    ).detach()
    phases = phases.detach()
    _validate_inputs(model, phases, targets, regions)
    original_requires_grad = {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    }
    prior = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    groups = model.parameter_groups()
    global_amplitudes = (
        groups['amplitudes'] if isinstance(model, DifferentiablePelvisMotion)
        else [model.raw_si_amplitude, model.raw_abdomen_amplitude]
    )
    stages: Sequence[tuple[str, list[torch.nn.Parameter], int]] = (
        (
            "temporal_global",
            groups["temporal"] + global_amplitudes,
            config.adam_steps_per_stage[0],
        ),
        (
            "directional_amplitudes",
            groups["temporal"] + groups["amplitudes"],
            config.adam_steps_per_stage[1],
        ),
        (
            "spatial",
            groups["temporal"] + groups["amplitudes"] + groups["spatial"],
            config.adam_steps_per_stage[2],
        ),
    )
    history: list[dict[str, float | str]] = []

    try:
        for stage_name, parameters, steps in stages:
            active = {id(parameter) for parameter in parameters}
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(
                    original_requires_grad[name] and id(parameter) in active
                )
            trainable = [
                parameter for parameter in parameters if parameter.requires_grad
            ]
            if not trainable or steps <= 0:
                continue
            optimizer = torch.optim.Adam(trainable, lr=config.adam_learning_rate)
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                loss, components, _ = motion_loss(
                    model,
                    phases,
                    targets,
                    regions=regions,
                    config=config,
                    prior_raw_parameters=prior,
                )
                loss.backward()
                optimizer.step()
                history.append(_record(stage_name, step, components))

        for name, parameter in model.named_parameters():
            parameter.requires_grad_(original_requires_grad[name])
        joint_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        if joint_parameters and config.lbfgs_steps > 0:
            optimizer = torch.optim.LBFGS(
                joint_parameters,
                lr=0.5,
                max_iter=config.lbfgs_steps,
                line_search_fn="strong_wolfe",
            )
            closure_step = 0

            def closure() -> Tensor:
                nonlocal closure_step
                optimizer.zero_grad(set_to_none=True)
                loss, components, _ = motion_loss(
                    model,
                    phases,
                    targets,
                    regions=regions,
                    config=config,
                    prior_raw_parameters=prior,
                )
                loss.backward()
                history.append(_record("joint_lbfgs", closure_step, components))
                closure_step += 1
                return loss

            optimizer.step(closure)
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(original_requires_grad[name])

    with torch.no_grad():
        predicted = model(phases).detach().cpu()
        physical = {
            name: value.detach().cpu()
            for name, value in model.physical_parameters().items()
        }
    return MotionFitResult(history, physical, predicted)


def save_motion_checkpoint(
    path: str | Path,
    model: MotionModel,
    result: MotionFitResult,
    *,
    metadata: Mapping[str, Any] | None = None,
    config: MotionFitConfig | None = None,
) -> None:
    """Save fitted state, physical parameters, loss history, and conventions."""
    payload = {
        "model_state_dict": model.state_dict(),
        "model_settings": _model_settings(model),
        "physical_parameters": result.physical_parameters,
        "losses": result.losses,
        "metadata": dict(metadata or {}),
        "config": asdict(config or MotionFitConfig()),
        "conventions": {
            "field_layout": "(phase,z,y,x,component)",
            "component_order": "(x,y,z)",
            "units": "world/LPS mm",
            "mapping": "forward reference-to-phase",
            "reference_phase": model.reference_phase,
        },
    }
    torch.save(payload, Path(path))


def load_motion_checkpoint(
    path: str | Path,
    model: MotionModel,
    *,
    map_location: str | torch.device | None = None,
) -> dict[str, Any]:
    """Restore a patient fit into a model with matching fixed geometry."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    settings = payload.get("model_settings")
    if settings is None:
        raise ValueError(
            "checkpoint is missing model_settings; re-save it with the original model"
        )
    # Checkpoints predating thorax-only mode always included the abdomen.
    if not isinstance(model, DifferentiablePelvisMotion):
        settings = {"enable_abdomen": True, **settings}
    if settings != _model_settings(model):
        raise ValueError(f"construct the model with checkpoint settings: {settings}")
    model.load_state_dict(payload["model_state_dict"])
    return payload
