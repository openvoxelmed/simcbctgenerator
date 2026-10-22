"""Deprecated: the motion models moved to momo (``momo-torch``).

The old import paths stay importable as aliases of the momo modules; import
from ``momo`` directly in new code.
"""

import importlib
import sys

_MODULES = {
    **{name: f"momo.{name}" for name in (
        "differentiable", "differentiable_motion", "differentiable_pelvis",
        "field_operations", "motion_fitting", "motion_population",
    )},
    **{name: f"momo.legacy.{name}" for name in (
        "apply_motion_field", "binary_operations_with_cupy", "custom_image_processing",
        "motion_deformation_model_abdomen", "motion_deformation_model_pelvis",
        "motion_deformation_model_thorax",
    )},
}

for _name, _target in _MODULES.items():
    try:
        sys.modules[f"{__name__}.{_name}"] = importlib.import_module(_target)
    except ImportError:  # the legacy CuPy models need the momo-torch[legacy] extra
        pass
