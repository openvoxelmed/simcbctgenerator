###############################################################################
# simcbctgenerator
#
# Copyright 2025 Lukas Zimmermann and Michael Rauter
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###############################################################################

from configparser import ConfigParser
from enum import Enum, auto
from typing import Any, Literal, Tuple, List, Optional, Union

import numpy as np
from pydantic import BaseModel, PrivateAttr, field_validator, model_validator

from pathlib import Path
from simcbctgenerator.utils.rtk_geometry import RTKGeometryData, parse_rtk_geometry_xml, create_geometry_data


class Errors(Enum):
    NOT_ALL_STRUCTURES = auto()
    NO_PLAN = auto()
    MULTIPLE_PLANS = auto()


class Vendor(str, Enum):
    ELEKTA = "elekta"
    VARIAN = "varian"

    @classmethod
    def from_value(cls, value: "Vendor | str") -> "Vendor":
        if isinstance(value, cls):
            return value
        normalized = value.lower()
        return cls(normalized)

class ImageType(Enum):
    DICOM = auto()
    NIFTI = auto()

class ImageCenter(Enum):
    PLANISOCENTER = auto()
    IMAGECENTER = auto()
    PTVCENTER = auto()

class ImagingModalityBase(BaseModel):
    image_type: ImageType
    image_center: ImageCenter
    image: str|None = None
    segmentation: str|None = None
    cbct: str|None = None
    ct_dir: Path
    seg_dir: Path

    def get_id(self, pat_path: Path) -> str:
        return pat_path.name


class XVI(ImagingModalityBase):
    plan_dir: Path
    cbct_dir: Path

    def get_id(self, pat_path:Path) -> str:
        return pat_path.name.split('_')[-1]

class SYNRAD(ImagingModalityBase):
    pass

    def get_id(self, pat_path:Path) -> str:
        return Path(pat_path).name

class DUMMY(ImagingModalityBase):
    pass
    def get_id(self, pat_path:Path) -> str:
        return 'DUMMY'

class ImagingModality(Enum):
    dicom = ImagingModalityBase(image_type=ImageType.DICOM, image_center=ImageCenter.IMAGECENTER, ct_dir=".", seg_dir=".")
    xvi = XVI(image_type = ImageType.DICOM, image_center = ImageCenter.PLANISOCENTER, ct_dir='CT_PLAN', seg_dir='CT_SET', plan_dir='DICOM_PLAN', cbct_dir='IMAGES')
    synrad = SYNRAD(image_type= ImageType.NIFTI, image_center = ImageCenter.IMAGECENTER, ct_dir='IMAGES', seg_dir='IMAGES', image='ct.nii.gz', segmentation='masks.nii.gz')
    synrad2025 = SYNRAD(image_type= ImageType.NIFTI, image_center = ImageCenter.IMAGECENTER, ct_dir='.', seg_dir='.', image='ct.mha', cbct='cbct.mha')
    dummy = DUMMY(image_type= ImageType.NIFTI, image_center = ImageCenter.IMAGECENTER, ct_dir='test/test_data', seg_dir='test/test_data', image='ct.nii.gz', segmentation='mask.nii.gz', cbct='cbct.nii.gz')
    dummy2 = DUMMY(image_type=ImageType.NIFTI, image_center=ImageCenter.IMAGECENTER, ct_dir='test/test_data/thorax', seg_dir='test/test_data/thorax', image='ct.mha', segmentation='mask.mha')


class PhysicsConfig(BaseModel):
    """X-ray physics and execution parameters for projection generation.

    Replaces DRRConfig. Includes both physics parameters (photon flux, scatter, exposure)
    and execution parameters (CUDA threads, block limits).
    """
    # X-ray physics parameters
    photon_flux: Optional[float] = None  # Photon flux in photons/mm²/mAs. If None, computed via spekpy.
    spr: float  # Scatter-to-Primary Ratio
    mAs: float  # milliampere-seconds (exposure)
    kv: float  # Kilovoltage peak
    saturation_factor: float = 1.0  # Detector saturation correction
    bp_amplitude:float # Beam profile amplitude for response estimation
    bp_std: float # Beam profile standard deviation for response estimation
    bp_floor: float = 0.0  # Minimum beam profile value (floor). Non-zero for Varian half-bowtie edge.
    bp_file: Optional[str] = None  # Measured bowtie (XVI BeamProfile_*.raw = F1/F0); multiplies the open-field profile.

    # Double-sigmoid beam profile parameters (Varian only).
    # When bp_ds_slope1 != 0 the double sigmoid replaces the Gaussian + hard floor.
    # All 0.0 → disabled (Gaussian model used instead).
    bp_ds_edge1: float = 0.0   # left sigmoid centre [mm, code x = linspace + offset convention]
    bp_ds_slope1: float = 0.0  # left sigmoid slope [1/mm]; non-zero enables double sigmoid
    bp_ds_Afloor: float = 0.0  # floor/peak ratio for the double sigmoid [0-1]
    bp_ds_edge2: float = 0.0   # right sigmoid centre [mm, same convention as bp_ds_edge1]
    bp_ds_slope2: float = 0.0  # right sigmoid slope [1/mm]

    # Beam filtration used for spekpy flux computation and polychromatic kernel.
    # Two-layer model: inherent tube filtration (always Al) + added flat filter.
    #
    # Elekta XVI:  inherent_filtration_al_mm=0  (lumped into filtration_mm=13.5 Al)
    # Varian OBI:  inherent_filtration_al_mm=2.5 (tube) + filtration_mm=0.4 Ti (flat)
    #
    # Separating the two matters for the polychromatic kernel: using only 0.4 mm Ti
    # without inherent filtration gives an unrealistically soft beam
    # (HVL ≈ 4.8 mm Al, Eff. E ≈ 41 keV) whereas the full model yields
    # HVL ≈ 6.25 mm Al, Eff. E ≈ 47 keV — matching real Varian OBI measurements.
    inherent_filtration_al_mm: float = 0.0   # inherent tube filtration [mm Al], applied first
    filtration_material: str = 'Al'           # added flat-filter material (spekpy name)
    filtration_mm: float = 13.5              # added flat-filter thickness [mm]
    filter_amplitude: float = 1.45  # Beam hardening filter amplitude
    filter_std: float = 164  # Beam hardening filter standard deviation

    # Polychromatic projection parameters
    polychromatic: bool = False  # Enable spectral beam-hardening simulation
    T1: float|None = 200.0   # Lower HU threshold: water -> bone transition start
    T2: float|None = 1500.0  # Upper HU threshold: water -> bone transition end
    # Spectral bowtie: read the bowtie factor (bp_file) as the transmission of an aluminium
    # bowtie and harden each pixel's spectrum accordingly (polychromatic only).
    bowtie_spectral: bool = False
    # Detector weighting of the spectrum: "photon_counting" or "energy_integrating" (CsI panel).
    detector_response: Literal["photon_counting", "energy_integrating"] = "photon_counting"
    csi_mm: float = 0.6  # CsI thickness for the energy-integrating response
    anode_angle: float = 14.0  # spekpy anode (target) angle [deg]
    # Beam profile and per-pixel spectrum: "parametric" = bp_* profile (and bp_file / bowtie_spectral);
    # "physical" = simcbctgenerator.beam (anode heel, oblique filtration, bowtie_poly, CsI), see
    # physics_config.ELEKTA_XVI_PHYSICAL_BEAM for fitted values.
    beam_model: Literal["parametric", "physical"] = "parametric"
    heel_direction: int = 1  # sign of spekpy's anode-cathode x along the panel offset from the central ray
    bowtie_poly: Optional[List[float]] = None  # Al [mm] vs x at the isocentre [units of 100 mm], np.polyval order

    # Detector gain: compensates for per-vendor differences in pixel area,
    # DQE, and scintillator efficiency so that simulated noise levels match
    # the real scanner.  Elekta (0.8 mm pixels) is the reference (gain=1.0).
    # Varian OBI has ~0.388 mm pixels → (0.8/0.388)^2 ≈ 4.25 to equalise.
    photon_gain: float = 1.0

    # Execution parameters
    threads: int = 8  # CUDA threads
    max_block_index: int = 200  # CUDA block limit

    # Scatter model: "flat" = spr x low-percentile primary, constant per view;
    # "qmc" = quasi-Monte Carlo scatter through the CT (simcbctgenerator.scatter).
    scatter_model: Literal["flat", "qmc"] = "flat"
    scatter_view_step: int = 8  # qmc: one scatter map per block of views, reused by its neighbours
    scatter_photons: int = 4096  # qmc: source photons per scatter map
    scatter_orders: int = 5      # qmc: scatter orders traced per photon

    # "flood": the open beam reads saturation_factor * 65535 in every pixel, so every pixel
    # clips at the same transmission; "raw": the panel clips raw counts before the flood-field
    # division, so pixels behind a thick bowtie clip later, as on a real panel.
    saturation_mode: Literal["flood", "raw"] = "flood"

    # Projection pre-corrections as the scanner applies them before FDK (simcbctgenerator.correction);
    # the corrected frames are written. Scatter: subtract scatter_correction_fraction x the true
    # scatter low-passed with a Gaussian of scatter_correction_sigma_mm on the panel, keeping at least
    # scatter_correction_floor x the measured signal. Water: map polychromatic line integrals to
    # water's at the reference energy, per detector column (polychromatic only).
    scatter_correction: bool = False
    scatter_correction_fraction: float = 0.85
    scatter_correction_sigma_mm: float = 40.0
    scatter_correction_floor: float = 0.05
    water_correction: bool = False

    # Ablation flags — disable individual noise/scatter components
    no_scatter: bool = False  # Disable scatter simulation (SPR set to 0)
    no_noise: bool = False    # Disable Poisson noise simulation

    model_config = {"allow_inf_nan": False}

    @model_validator(mode="after")
    def check_physics(self):
        for name in ("kv", "mAs", "photon_gain", "saturation_factor", "bp_std", "csi_mm",
                     "scatter_view_step", "scatter_photons", "scatter_orders"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.photon_flux is not None and self.photon_flux <= 0:
            raise ValueError("photon_flux must be positive")
        if min(self.spr, self.filtration_mm, self.inherent_filtration_al_mm, self.scatter_correction_sigma_mm) < 0:
            raise ValueError("Scatter and filtration values must be nonnegative")
        if not (0 <= self.scatter_correction_floor <= 1 and 0 <= self.scatter_correction_fraction <= 1):
            raise ValueError("Scatter correction fractions must lie in [0, 1]")
        if self.polychromatic or (self.scatter_model == "qmc" and not self.no_scatter):
            if self.T1 is None or self.T2 is None or self.T1 >= self.T2:
                raise ValueError("Expected T1 < T2")
        return self


class GeometryConfig(BaseModel):
    """Complete CBCT geometry configuration.

    Contains all parameters that can be defined in RTK XML geometry files:
    - C-arm geometry (source distances, detector offset)
    - Detector specifications (size, pixels)
    - Acquisition angles
    Supports XML override for per-angle geometry variations.
    """
    # C-arm geometry
    source_origin_distance: float  # Source to isocenter distance (mm)
    source_detector_distance: float  # Source to detector distance (mm)
    detector_offset: float  # Detector lateral offset (mm)

    # Detector specifications
    detector_size_h: float  # Detector height in mm
    detector_size_w: float  # Detector width in mm
    detector_pixels_h: int  # Number of pixels vertically
    detector_pixels_w: int  # Number of pixels horizontally

    # Acquisition angles
    start_angle: float = 0.0  # Start gantry angle (degrees, 0-360 convention)
    end_angle: float = 360.0  # End gantry angle (degrees, 0-360 convention)
    angle_increments: float = 1.0  # Angle increment between projections

    # Optional RTK XML geometry file (overrides all geometry if provided)
    geometry_xml_path: Optional[str] = None

    @model_validator(mode="after")
    def check_geometry(self):
        if not 0 < self.source_origin_distance < self.source_detector_distance:
            raise ValueError("Expected 0 < source_origin_distance < source_detector_distance")
        if min(self.detector_size_h, self.detector_size_w, self.detector_pixels_h, self.detector_pixels_w) <= 0:
            raise ValueError("Detector dimensions must be positive")
        if not self.geometry_xml_path and (self.end_angle - self.start_angle) * self.angle_increments <= 0:
            raise ValueError("Angle increment must advance from start_angle to end_angle")
        return self

    # Private cached properties
    _pixel_size: tuple[float, float] = PrivateAttr(default=None)
    _geometry_data: Optional[RTKGeometryData] = PrivateAttr(default=None)

    class Config:
        arbitrary_types_allowed = True
        allow_inf_nan = False

    @property
    def pixel_size(self) -> tuple[float, float]:
        """Compute detector pixel spacing as ``(x, y)`` in mm."""
        if self._pixel_size is None:
            self._pixel_size = (
                self.detector_size_w / self.detector_pixels_w,
                self.detector_size_h / self.detector_pixels_h,
            )
        return self._pixel_size

    @property
    def angles(self) -> np.ndarray:
        """Compute angle array from start/end/increments."""
        return np.arange(self.start_angle, self.end_angle, self.angle_increments)

    @property
    def num_projections(self) -> int:
        """Number of projections in the scan."""
        return len(self.angles)

    @property
    def has_xml_geometry(self) -> bool:
        """Check if RTK XML geometry is configured."""
        return self.geometry_xml_path is not None

    def get_geometry_data(self) -> RTKGeometryData:
        """Get or create geometry data with per-angle offsets.

        When geometry_xml_path is set, loads all geometry from XML.
        Otherwise, creates geometry data from config values with fixed offset.
        """
        if self._geometry_data is None:
            if self.geometry_xml_path is not None:
                self._geometry_data = parse_rtk_geometry_xml(self.geometry_xml_path)
            else:
                self._geometry_data = create_geometry_data(
                    angles=self.angles,
                    detector_offset=self.detector_offset,
                    source_to_isocenter=self.source_origin_distance,
                    source_to_detector=self.source_detector_distance
                )
        return self._geometry_data

    @property
    def geometry_data(self) -> RTKGeometryData:
        """Cached geometry data property."""
        return self.get_geometry_data()

    def get_effective_source_origin_distance(self) -> float:
        """Get source-to-isocenter distance (from XML if available, else config)."""
        if self.has_xml_geometry:
            return self.geometry_data.source_to_isocenter
        return self.source_origin_distance

    def get_effective_source_detector_distance(self) -> float:
        """Get source-to-detector distance (from XML if available, else config)."""
        if self.has_xml_geometry:
            return self.geometry_data.source_to_detector
        return self.source_detector_distance

    @property
    def effective_angles(self) -> np.ndarray:
        """Get projection angles (from XML if available, else config)."""
        if self.has_xml_geometry:
            return self.geometry_data.angles
        return self.angles

    def get_offset_at_index(self, idx: int) -> tuple[float, float]:
        """Get (offset_x, offset_y) for projection index."""
        return self.geometry_data.get_offsets_at_index(idx)

    def get_offset_at_angle(self, angle: float) -> tuple[float, float]:
        """Get (offset_x, offset_y) for given angle.

        Uses angle-based lookup for XML geometry, falls back to index 0 for config.
        """
        if self.has_xml_geometry:
            return self.geometry_data.get_offsets_at_angle(angle % 360)
        # For config-based geometry, offset is constant
        return self.geometry_data.get_offsets_at_index(0)


class ReconstructionVolumeConfig(BaseModel):
    """Reconstruction volume specifications."""
    recon_size: List[int]  # Voxel dimensions [x, y, z]
    recon_origin: List[float]  # Origin in mm [x, y, z]
    recon_spacing: List[float]  # Voxel spacing in mm [x, y, z]


    model_config = {"allow_inf_nan": False}

    @model_validator(mode="after")
    def check_volume(self):
        if any(len(v) != 3 for v in (self.recon_size, self.recon_spacing, self.recon_origin)):
            raise ValueError("Reconstruction vectors require three components")
        if min(*self.recon_size, *self.recon_spacing) <= 0:
            raise ValueError("Reconstruction size and spacing must be positive")
        return self


class CBCTSystemConfig(BaseModel):
    """Complete CBCT system configuration.

    Replaces ReconConfig. Composes physics, geometry, and reconstruction volume configs
    into a single system configuration.
    """
    vendor: Vendor = Vendor.ELEKTA
    protocol: str | None = None
    physics: PhysicsConfig
    geometry: GeometryConfig
    reconstruction_volume: ReconstructionVolumeConfig

    def gantry_angle(self, angle: float) -> float:
        return float(angle) + (180.0 if self.vendor == Vendor.ELEKTA else 90.0)

    # Private cache for geometry_data accessed through geometry
    _geometry_data: Optional[RTKGeometryData] = PrivateAttr(default=None)

    class Config:
        arbitrary_types_allowed = True

    @classmethod
    def for_vendor(cls, vendor: Vendor | str) -> "CBCTSystemConfig":
        """Create a default system configuration for a supported vendor."""
        from .protocols import vendor_config
        return vendor_config(Vendor.from_value(vendor))

    def to_yaml(self) -> str:
        """Serialize a fully resolved, reusable V2 system protocol."""
        from .protocols import dump_config
        return dump_config(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CBCTSystemConfig":
        from .protocols import resolve_config
        return resolve_config(protocol=path)

    @classmethod
    def elekta_defaults(cls) -> "CBCTSystemConfig":
        """Create CBCTSystemConfig with Elekta XVI default parameters."""
        return cls.for_vendor(Vendor.ELEKTA)

    @classmethod
    def varian_defaults(cls) -> "CBCTSystemConfig":
        """Create CBCTSystemConfig with Varian TrueBeam default parameters."""
        return cls.for_vendor(Vendor.VARIAN)

    @classmethod
    def from_ini(cls, ini_path: Union[str, Path]) -> "CBCTSystemConfig":
        """Load a system configuration from an INI file."""
        ini_path = Path(ini_path)
        if not ini_path.exists():
            raise FileNotFoundError(f"INI config file not found: {ini_path}")

        parser = ConfigParser()
        parser.read(ini_path)

        def parse_value(value: str) -> Any:
            value = value.strip()
            lowered = value.lower()
            if lowered in {"true", "false", "yes", "no"}:
                return lowered in {"true", "yes"}
            if "," in value:
                return [parse_value(item) for item in value.split(",") if item != ""]
            try:
                return int(value)
            except ValueError:
                pass
            try:
                return float(value)
            except ValueError:
                return value

        def section_dict(name: str) -> dict[str, Any]:
            if not parser.has_section(name):
                raise ValueError(f"Missing [{name}] section in {ini_path}")
            return {key: parse_value(value) for key, value in parser.items(name)}

        physics_values = section_dict("PhysicsConfig")
        # ConfigParser lowercases INI keys; restore case-sensitive model names
        # such as mAs, T1 and T2 before validation.
        vendor = Vendor.from_value(physics_values.pop("vendor", "elekta"))
        physics_names = {name.lower(): name for name in PhysicsConfig.model_fields}
        physics = PhysicsConfig(**{physics_names.get(key, key): value
                                  for key, value in physics_values.items()})
        geometry = GeometryConfig(**section_dict("GeometryConfig"))
        reconstruction_volume = ReconstructionVolumeConfig(**section_dict("ReconstructionVolumeConfig"))
        return cls(
            vendor=vendor,
            protocol=ini_path.stem,
            physics=physics,
            geometry=geometry,
            reconstruction_volume=reconstruction_volume,
        )

    @classmethod
    def from_preset(cls, preset_name: str) -> "CBCTSystemConfig":
        """Load a system configuration from a packaged INI preset."""
        from simcbctgenerator.utils.arg_parser import resolve_config_path

        return cls.from_ini(resolve_config_path(preset_name))

    @staticmethod
    def list_presets() -> list[str]:
        """List available packaged INI preset names."""
        from simcbctgenerator.utils.arg_parser import discover_config_presets

        return sorted(discover_config_presets())

    @staticmethod
    def preset_path(preset_name: str) -> Path:
        """Resolve a preset name to its packaged INI file path."""
        from simcbctgenerator.utils.arg_parser import resolve_config_path

        return resolve_config_path(preset_name)

    def _updated(self, section: str, updates: dict) -> "CBCTSystemConfig":
        # Revalidation also clears derived geometry cached by the original instance.
        model = getattr(self, section)
        names = {key.lower(): key for key in type(model).model_fields}
        data = self.model_dump()
        seen = set()
        for key, value in updates.items():
            field = names.get(key.lower())
            if field is None or field in seen:
                raise ValueError(f"Unknown or duplicate {section} parameter {key!r}")
            seen.add(field)
            data[section][field] = value
        return type(self).model_validate(data)

    def with_physics(self, **updates) -> "CBCTSystemConfig":
        """Return validated settings with a new exposure, spectrum or correction."""
        return self._updated("physics", updates)

    def with_geometry(self, **updates) -> "CBCTSystemConfig":
        """Return validated settings with new acquisition geometry."""
        return self._updated("geometry", updates)

    def with_reconstruction_volume(self, **updates) -> "CBCTSystemConfig":
        """Return validated settings with a new reconstruction grid."""
        return self._updated("reconstruction_volume", updates)

    # Backward compatibility properties - delegate to sub-configs
    @property
    def pixel_size(self) -> tuple[float, float]:
        """Detector pixel size."""
        return self.geometry.pixel_size

    @property
    def angles(self) -> np.ndarray:
        """Projection angles array."""
        return self.geometry.angles

    @property
    def has_xml_geometry(self) -> bool:
        """Check if RTK XML geometry is configured."""
        return self.geometry.has_xml_geometry

    @property
    def geometry_data(self) -> RTKGeometryData:
        """Get or create geometry data with per-angle offsets."""
        if self._geometry_data is None:
            self._geometry_data = self.geometry.get_geometry_data()
        return self._geometry_data

    @property
    def effective_source_origin_distance(self) -> float:
        """Get source-to-isocenter distance (from XML if available, else config)."""
        return self.geometry.get_effective_source_origin_distance()

    @property
    def effective_source_detector_distance(self) -> float:
        """Get source-to-detector distance (from XML if available, else config)."""
        return self.geometry.get_effective_source_detector_distance()

    @property
    def effective_angles(self) -> np.ndarray:
        """Get projection angles (from XML if available, else config)."""
        return self.geometry.effective_angles

    def get_offset_at_index(self, idx: int) -> tuple[float, float]:
        """Get (offset_x, offset_y) for projection index."""
        return self.geometry_data.get_offsets_at_index(idx)

    def get_offset_at_angle(self, angle: float) -> tuple[float, float]:
        """Get (offset_x, offset_y) for given angle."""
        return self.geometry.get_offset_at_angle(angle)

    # Direct property access for backward compatibility
    @property
    def detector_offset(self) -> float:
        return self.geometry.detector_offset

    @property
    def source_origin_distance(self) -> float:
        return self.geometry.source_origin_distance

    @property
    def source_detector_distance(self) -> float:
        return self.geometry.source_detector_distance

    @property
    def detector_size_h(self) -> float:
        return self.geometry.detector_size_h

    @property
    def detector_size_w(self) -> float:
        return self.geometry.detector_size_w

    @property
    def detector_pixels_h(self) -> int:
        return self.geometry.detector_pixels_h

    @property
    def detector_pixels_w(self) -> int:
        return self.geometry.detector_pixels_w

    @property
    def recon_size(self) -> List[int]:
        return self.reconstruction_volume.recon_size

    @property
    def recon_origin(self) -> List[float]:
        return self.reconstruction_volume.recon_origin

    @property
    def recon_spacing(self) -> List[float]:
        return self.reconstruction_volume.recon_spacing

    @property
    def geometry_xml_path(self) -> Optional[str]:
        return self.geometry.geometry_xml_path

    @property
    def bp_amplitude(self) -> float:
        return self.physics.bp_amplitude

    @property
    def bp_std(self) -> float:
        return self.physics.bp_std

    @property
    def bp_floor(self) -> float:
        return self.physics.bp_floor

    @property
    def bp_file(self) -> Optional[str]:
        return self.physics.bp_file

    @property
    def bp_ds_edge1(self) -> float:
        return self.physics.bp_ds_edge1

    @property
    def bp_ds_slope1(self) -> float:
        return self.physics.bp_ds_slope1

    @property
    def bp_ds_Afloor(self) -> float:
        return self.physics.bp_ds_Afloor

    @property
    def bp_ds_edge2(self) -> float:
        return self.physics.bp_ds_edge2

    @property
    def bp_ds_slope2(self) -> float:
        return self.physics.bp_ds_slope2

    @property
    def filter_amplitude(self) -> float:
        return self.physics.filter_amplitude

    @property
    def filter_std(self) -> float:
        return self.physics.filter_std


#TODO: refactor to make ELEKTA format not mandatory
class PatientConfig(BaseModel):
    plan_dir: str #= 'DICOM_PLAN'
    ct_dir: str #= 'CT_SET'
    cbct_dir: str #= 'IMAGES'
    export_structures: List[str] #= {'bowel', 'bladder', 'rectum'}
    priority: List[int]
    cm_mask: str|None = None
    use_totalsegmentator: bool = False  # Auto-generate export_structures using TotalSegmentator
    ct_slice_spacing: float | None = None  # Interpolate CT and masks to this slice spacing (mm) before projection
    image_modality: ImagingModality

    @field_validator('image_modality', mode='before')
    @classmethod
    def validate_motion_type(cls, v):
        """Accept string values like 'xvi', 'synrad' or 'dummy' and convert to enum."""
        if isinstance(v, str):
            try:
                return ImagingModality[v.lower()]
            except KeyError:
                raise ValueError(f"Invalid motion type: {v}. Must be {', '.join([m.name for m in ImagingModality])}.")
        return v

def sample_motion_config(
    motion_type: "MotionConfig.MotionType",
    amplitude_range: Tuple[float, float],
    frequency_range: Tuple[float, float],
    time_per_projection: float,
    uncertainty_range: Tuple[float, float] = (0.01, 0.05),
    phase_offset_breathing: float = 0.0,
    amplitude_heart: Optional[float] = None,
    frequency_heartbeat: int = 80,
    phase_offset_heart: float = 0.0,
    rng: Optional[np.random.Generator] = None
) -> "MotionConfig":
    """Sample random motion parameters for a patient.

    Motion surrogate organs are automatically inferred from motion_type:
    - PELVIS → bowel
    - THORAX → heart, aorta, lung, spine
    - ABDOMEN → bowel + heart, aorta, lung, spine (blended thorax/pelvis)

    Args:
        motion_type: Type of motion model (PELVIS or THORAX)
        amplitude_range: (min, max) amplitude of breathing motion
        frequency_range: (min, max) breathing frequency in breaths per minute
        time_per_projection: Time per projection in seconds (vendor-defined)
        uncertainty_range: (min, max) temporal uncertainty in seconds, sampled per patient
        phase_offset_breathing: Phase offset for breathing in radians
        amplitude_heart: Amplitude of heart motion (for THORAX type)
        frequency_heartbeat: Heart rate in beats per minute, default 80
        phase_offset_heart: Phase offset for heart in radians
        rng: Random number generator (uses default if None)

    Returns:
        MotionConfig with randomly sampled parameters
    """
    if rng is None:
        rng = np.random.default_rng()

    amplitude = rng.uniform(*amplitude_range)
    frequency = int(rng.uniform(*frequency_range))
    uncertainty = rng.uniform(*uncertainty_range)

    return MotionConfig(
        motion_type=motion_type,
        amplitude_breathing=amplitude,
        amplitude_heart=amplitude_heart,
        phase_offset_breathing=phase_offset_breathing,
        phase_offset_heart=phase_offset_heart,
        frequency_breathing=frequency,
        frequency_heartbeat=frequency_heartbeat,
        time_per_projection=time_per_projection,
        uncertainty=uncertainty
    )

#TODO: include function for random sampling of motion config
class MotionConfig(BaseModel):
    class MotionType(Enum):
        PELVIS = auto()
        THORAX = auto()
        ABDOMEN = auto()

    """Configuration for motion."""
    motion_type: MotionType
    amplitude_breathing: float  # = 10
    amplitude_heart: float|None = None
    phase_offset_breathing: float = 0.0 # phase offset for breathing state in radians - 2*pi equals 0 phase offset
    phase_offset_heart: float = 0.0  # phase offset for heart state in radians - 2*pi equals 0 phase offset
    # frequncy --> breathing
    contour_name: str | None = None  # DEPRECATED: Surrogate organs now inferred from motion_type
    # phases:int #= 10
    # info for dynamic loading of CT
    frequency_breathing: int  # = 20 # breaths per minute (12-20)
    frequency_heartbeat: int|None=None  # = 80 # heartbeats per minute (60-100)
    time_per_projection: float  # = 0.18 # seconds
    uncertainty: float  # = 0.02 # seconds
    frequency_breathing_uncertainty: float|None = None  # breaths per minute
    # Thorax/abdomen lung motion. By default everything within lung_support (chest wall and ribs included) moves
    # along the lung trend and the spine stays fixed, as in the pre-momo simulator. sliding_lung_motion=True lets the
    # lung slide along the chest wall instead: only the lung and the tissue pushed along its surface normal move.
    # lung_support: reach of the lung motion beyond the lung surface in voxels (default: amplitude_breathing).
    # lung_motion_scale multiplies the lung displacement (not the heart's).
    sliding_lung_motion: bool = False
    lung_support: float | None = None
    lung_motion_scale: float = 1.0
    seed: int | None = None  # seed of the per-projection timing jitter (None: not reproducible)

    _time_per_breathing_cycle: int = PrivateAttr(default=None)
    _time_per_heartbeat_cycle: int = PrivateAttr(default=None)

    @field_validator('motion_type', mode='before')
    @classmethod
    def validate_motion_type(cls, v):
        """Accept string values like 'PELVIS' or 'THORAX' and convert to enum."""
        if isinstance(v, str):
            try:
                return cls.MotionType[v.upper()]
            except KeyError:
                raise ValueError(f"Invalid motion type: {v}. Must be {', '.join([m.name for m in cls.MotionType])}")
        return v

    @field_validator('contour_name', mode='after')
    @classmethod
    def validate_contour_name(cls, v):
        """Warn if contour_name is provided (deprecated field)."""
        if v is not None:
            import warnings
            warnings.warn(
                "The 'contour_name' field is deprecated. "
                "Motion surrogate organs are now automatically inferred from motion_type "
                "(PELVIS → bowel, THORAX → heart/aorta/lung/spine, "
                "ABDOMEN → bowel + heart/aorta/lung/spine). "
                "This field will be removed in v2.0.",
                DeprecationWarning,
                stacklevel=2
            )
        return v

    @property
    def time_per_breathing_cycle(self) -> float:
        if self._time_per_breathing_cycle is None:
            self._time_per_breathing_cycle = 60 / (self.frequency_breathing)
        return self._time_per_breathing_cycle

    @property
    def time_per_breathing_half_cycle(self) -> float:
        return self.time_per_breathing_cycle / 2

    @property
    def time_per_heartbeat_cycle(self) -> float:
        if self._time_per_heartbeat_cycle is None:
            self._time_per_heartbeat_cycle = 60 / (self.frequency_heartbeat)
        return self._time_per_heartbeat_cycle

    @property
    def time_per_heartbeat_half_cycle(self) -> float:
        return self.time_per_heartbeat_cycle / 2

    @property
    def effective_frequency_breathing(self) -> float:
        """Return breathing frequency including uncertainty if set."""
        if self.frequency_breathing_uncertainty is not None:
             return np.random.normal(self.frequency_breathing, self.frequency_breathing_uncertainty)
        return self.frequency_breathing


class PhantomConfig(BaseModel):
    """Configuration for phantom generation."""
    phantom_path: str
    intensity_factor: float = 1.0
    water_threshold: float = 300.0
    enhancement_factor: float = 4.0
    lower_threshold: float = -600.0
    body_threshold: float = -200.0
    gaussian_sigma: float = 2.0
    noise_range: Tuple[float, float] = (-35.0, 35.0)
