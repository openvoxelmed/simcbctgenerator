"""Resolve legacy INI names for the system settings importer."""

from pathlib import Path


def discover_config_presets():
    presets = {}
    for path in (Path(__file__).resolve().parents[1] / "configs").glob("*.ini"):
        presets[path.stem] = path
        presets[
            path.stem.replace("_config", "").replace("config_", "").replace("_", "-")
        ] = path
    return presets


def resolve_config_path(config_input):
    path = Path(config_input)
    if path.is_file() and path.suffix == ".ini":
        return path
    try:
        return discover_config_presets()[str(config_input)]
    except KeyError:
        raise FileNotFoundError(f"Unknown INI preset {config_input}") from None
