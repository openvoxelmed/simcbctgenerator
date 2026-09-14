"""Public PyTorch motion API, independent of legacy CUDA preprocessing."""

from .differentiable_motion import (
    DifferentiableThoraxAbdomenMotion,
    FixedMotionGeometry,
    MotionModelInitialValues,
    preprocess_fixed_geometry,
)
from .field_operations import (
    bending_energy,
    compose_displacements,
    invert_displacement,
    jacobian_determinant,
    smoothness_energy,
    warp_volume,
)
from .differentiable_pelvis import (
    DifferentiablePelvisMotion,
    FixedPelvisMotionGeometry,
    PelvisMotionInitialValues,
    preprocess_pelvis_geometry,
)
from .motion_fitting import (
    MotionFitConfig,
    MotionFitResult,
    MotionLossWeights,
    anatomical_region_masks,
    fit_patient_motion,
    load_motion_checkpoint,
    motion_loss,
    save_motion_checkpoint,
)

__all__ = [
    "DifferentiablePelvisMotion",
    "FixedPelvisMotionGeometry",
    "PelvisMotionInitialValues",
    "preprocess_pelvis_geometry",
    "DifferentiableThoraxAbdomenMotion",
    "FixedMotionGeometry",
    "MotionModelInitialValues",
    "preprocess_fixed_geometry",
    "bending_energy",
    "compose_displacements",
    "invert_displacement",
    "jacobian_determinant",
    "smoothness_energy",
    "warp_volume",
    "MotionFitConfig",
    "MotionFitResult",
    "MotionLossWeights",
    "anatomical_region_masks",
    "fit_patient_motion",
    "load_motion_checkpoint",
    "motion_loss",
    "save_motion_checkpoint",
]
