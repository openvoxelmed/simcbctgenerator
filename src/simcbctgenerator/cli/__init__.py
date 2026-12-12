"""Load legacy CLI entry points only when requested."""

from importlib import import_module

__all__ = [
    "segmentation_main",
    "segmentation_pipeline",
    "reconstruction_main",
    "reconstruction_pipeline",
    "regression_main",
    "regression_pipeline",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module, function = name.split("_")
    return getattr(import_module(f".{module}", __name__), function)
