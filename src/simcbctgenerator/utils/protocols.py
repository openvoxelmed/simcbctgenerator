"""One configuration path for scanner presets, YAML protocols and legacy system INIs."""

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .config import (
    CBCTSystemConfig,
    GeometryConfig,
    PhysicsConfig,
    ReconstructionVolumeConfig,
    Vendor,
)

ROOT = Path(__file__).resolve().parents[1] / "configs"
SCANNERS = {"elekta_xvi": Vendor.ELEKTA, "varian_obi": Vendor.VARIAN}
QUALITY = ("fast", "balanced", "reference")
# Names used by older training scripts. Only the acquisition sections are shared.
ALIASES = {
    "segmentation_elekta": ("elekta_xvi", "pelvis"),
    "segmentation_synthrad": ("elekta_xvi", "pelvis"),
    "segmentation_synthrad_hn": ("elekta_xvi", "head_neck"),
    "segmentation_synthrad_thorax": ("elekta_xvi", "synthrad_thorax"),
    "segmentation_synthrad_abdomen": ("elekta_xvi", "synthrad_abdomen"),
    "segmentation_xvi_abdomen": ("elekta_xvi", "abdomen"),
    "segmentation_xvi_thorax": ("elekta_xvi", "thorax"),
    "segmentation_varian": ("varian_obi", "pelvis"),
    "segmentation_varian_synthrad": ("varian_obi", "synthrad_pelvis"),
}


class _Loader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        event = self.peek_event()
        if getattr(event, "anchor", None):
            raise ValueError(
                f"YAML anchors and aliases are unsupported at {event.start_mark}"
            )
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        keys = set()
        for key, _ in node.value:
            if key.tag != "tag:yaml.org,2002:str" or key.value in keys:
                raise ValueError(
                    f"Duplicate or invalid YAML key {key.value!r} at {key.start_mark}"
                )
            keys.add(key.value)
        return super().construct_mapping(node, deep)


# Keep ordinary words like "on" as strings. Accept scientific notation such as 4.16e5.
_Loader.yaml_implicit_resolvers = {
    key: [entry for entry in entries if entry[0] != "tag:yaml.org,2002:bool"]
    for key, entries in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(true|false)$"), list("tf")
)
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?[0-9]+(?:[.][0-9]*)?[eE][-+]?[0-9]+$"),
    list("+-0123456789"),
)


class Protocol(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: Literal[2]
    scanner: str
    name: str | None = None
    quality: Literal["fast", "balanced", "reference"] | None = None
    physics: dict = {}
    geometry: dict = {}
    reconstruction: dict = {}


class _Scanner(Protocol):
    time_per_projection: float = Field(gt=0)


class _Quality(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[2]
    physics: dict


def _read(path, model):
    try:
        with path.open(encoding="utf-8") as file:
            return model.model_validate(yaml.load(file, Loader=_Loader))
    except (yaml.YAMLError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _section(model, *layers):
    names = {key.lower(): key for key in model.model_fields}
    values = {}
    for layer in layers:
        for key, value in layer.items():
            if key not in names:
                raise ValueError(f"Unknown {model.__name__} key {key!r}")
            values[names[key]] = value
    return model.model_validate(values, strict=True)


def _build(base, protocol=None):
    p = protocol or base
    return CBCTSystemConfig(
        vendor=SCANNERS[base.scanner],
        protocol=p.name,
        physics=_section(PhysicsConfig, base.physics, p.physics),
        geometry=_section(GeometryConfig, base.geometry, p.geometry),
        reconstruction_volume=_section(
            ReconstructionVolumeConfig, base.reconstruction, p.reconstruction
        ),
    )


_BASE = {name: _read(ROOT / "scanners" / f"{name}.yaml", _Scanner) for name in SCANNERS}
_QUALITY_PHYSICS = {
    name: _read(ROOT / "simulation" / f"{name}.yaml", _Quality).physics
    for name in QUALITY
}
# Compatibility for metadata readers and motion timing. Values come from the same scanner files.
MANUFACTURER_DEFAULTS = {}
for key, spec in _BASE.items():
    if spec.scanner != key:
        raise ValueError(f"Scanner name mismatch for {key}")
    system = _build(spec)
    MANUFACTURER_DEFAULTS[system.vendor.value] = {
        **system.physics.model_dump(),
        **system.geometry.model_dump(),
        "time_per_projection": spec.time_per_projection,
    }


def vendor_config(vendor):
    return _build(
        next(base for name, base in _BASE.items() if SCANNERS[name] == vendor)
    )


def _quality(config, quality, explicit=()):
    if quality not in QUALITY:
        raise ValueError(f"Unknown quality {quality!r}")
    physics = config.physics
    defaults = {k: v for k, v in _QUALITY_PHYSICS[quality].items() if k not in explicit}
    defaults.setdefault("scatter_correction", True)
    defaults.setdefault(
        "water_correction", defaults.get("polychromatic", physics.polychromatic)
    )
    changes = {k: v for k, v in defaults.items() if k not in explicit}
    updated = _section(
        PhysicsConfig, {k.lower(): v for k, v in physics.model_dump().items()}, changes
    )
    return config.model_copy(update={"physics": updated})


def scanner_config(scanner: str, quality: str = "balanced") -> CBCTSystemConfig:
    if scanner not in SCANNERS:
        raise ValueError(f"Unknown scanner {scanner!r}")
    return _quality(_build(_BASE[scanner]), quality)


# The two legacy XVI protocols share the same acquisition and reconstruction.
_SHARED = {("elekta_xvi", "abdomen"): "thorax"}


def list_protocols(scanner):
    """List V2 protocols packaged for a scanner."""
    if scanner not in SCANNERS:
        raise ValueError(f"Unknown scanner {scanner!r}")
    names = {path.stem for path in (ROOT / "protocols" / scanner).glob("*.yaml")}
    return sorted(names | {alias for owner, alias in _SHARED if owner == scanner})


def _protocol(scanner, protocol):
    path = Path(protocol)
    name = None
    if path.suffix.lower() == ".ini":
        return CBCTSystemConfig.from_ini(path), None
    if path.suffix.lower() not in (".yaml", ".yml"):
        name = str(protocol).lower().replace("-", "_")
        owner, name = ALIASES.get(name, (scanner or "elekta_xvi", name))
        if not name.isidentifier() or owner not in SCANNERS:
            raise ValueError(f"Invalid protocol {protocol!r}")
        filename = _SHARED.get((owner, name), name)
        path = ROOT / "protocols" / owner / f"{filename}.yaml"
        if not path.exists():
            if name.startswith("segmentation_"):
                return CBCTSystemConfig.from_preset(str(protocol)), None
            raise ValueError(
                f"Unknown {owner} protocol {name!r}. Available protocols: {', '.join(list_protocols(owner))}"
            )
    spec = _read(path, Protocol)
    if spec.scanner not in SCANNERS:
        raise ValueError(f"Unknown scanner {spec.scanner!r}")
    if scanner is not None and scanner != spec.scanner:
        raise ValueError(f"Scanner {scanner!r} conflicts with {spec.scanner} protocol")
    if name is not None:
        spec.name = name
    elif "name" not in spec.model_fields_set:
        spec.name = path.stem
    return _build(_BASE[spec.scanner], spec), spec.quality


def resolve_config(
    scanner=None,
    quality=None,
    protocol=None,
    config=None,
    mas=None,
    kv=None,
    detector_offset=None,
):
    if config is not None and protocol is not None:
        raise ValueError("Choose either config or protocol")
    if protocol is not None:
        config, preset_quality = _protocol(scanner, protocol)
        if quality is None:
            config = _quality(
                config, preset_quality or "balanced", config.physics.model_fields_set
            )
    if config is None:
        config = scanner_config(scanner or "elekta_xvi", quality or "balanced")
    elif quality is not None:
        config = _quality(config, quality)
    if scanner is not None and SCANNERS.get(scanner) != config.vendor:
        raise ValueError(
            f"Scanner {scanner!r} conflicts with {config.vendor.value} configuration"
        )
    if detector_offset is not None:
        if config.has_xml_geometry:
            raise ValueError("XML geometry supplies detector offsets")
        config = config.with_geometry(detector_offset=detector_offset)
    if mas is not None:
        config = config.with_physics(mAs=mas)
    if kv is not None and kv != config.physics.kv:
        config = config.with_physics(kv=kv, photon_flux=None)
    return CBCTSystemConfig.model_validate(config.model_dump())


def dump_config(config):
    scanner = next(name for name, vendor in SCANNERS.items() if vendor == config.vendor)
    spec = Protocol(
        schema_version=2,
        scanner=scanner,
        name=config.protocol,
        physics={k.lower(): v for k, v in config.physics.model_dump().items()},
        geometry=config.geometry.model_dump(),
        reconstruction=config.reconstruction_volume.model_dump(),
    )
    return yaml.safe_dump(
        spec.model_dump(exclude_unset=True), sort_keys=False, default_flow_style=False
    )
