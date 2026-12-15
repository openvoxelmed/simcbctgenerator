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

"""Local Elekta XVI metadata parser compatible with published PyPI xdrt."""

from __future__ import annotations

import configparser
from dataclasses import dataclass
from datetime import date, datetime
import math
from pathlib import Path, PureWindowsPath

import numpy as np

DEFAULT_REFERENCE_LEVEL = 1000
DEFAULT_REFERENCE_WINDOW = 500


@dataclass(frozen=True)
class XVIMetadata:
    """Parsed metadata for an Elekta XVI CBCT reconstruction directory."""

    patient_id: str
    first_name: str
    last_name: str
    date_of_birth: date
    treatment_uid: str
    scan_uid: str
    reconstruction_datetime: datetime
    reconstruction_filename: Path
    reference_cache_directory: str | None
    level: int | float
    window: int | float
    alignment_matrix: np.ndarray | None


def _find_section(parser: configparser.ConfigParser, name: str) -> str | None:
    if parser.has_section(name):
        return name
    lowered = name.lower()
    for section in parser.sections():
        if section.lower() == lowered:
            return section
    return None


def _get_optional(
    parser: configparser.ConfigParser,
    section: str,
    option: str,
) -> str | None:
    actual_section = _find_section(parser, section)
    if actual_section is None or not parser.has_option(actual_section, option):
        return None
    value = parser.get(actual_section, option).strip()
    return value if value else None


def _get_required(
    parser: configparser.ConfigParser,
    section: str,
    option: str,
    recon_dir: Path,
) -> str:
    value = _get_optional(parser, section, option)
    if value is None:
        raise ValueError(
            f"Missing required XVI metadata field [{section}] {option} in {recon_dir}"
        )
    return value


def _parse_number(
    raw_value: str | None,
    default: int | float,
    field_name: str,
    recon_dir: Path,
) -> int | float:
    if raw_value is None:
        return default
    try:
        numeric = float(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid numeric value for {field_name} in {recon_dir}: {raw_value!r}"
        ) from exc
    if not math.isfinite(numeric):
        raise ValueError(
            f"Non-finite numeric value for {field_name} in {recon_dir}: {raw_value!r}"
        )
    if numeric.is_integer():
        return int(numeric)
    return numeric


def parse_alignment_matrix(raw_value: str | None) -> np.ndarray | None:
    """Parse ``[ALIGNMENT] onlinetoreftransformcorrection`` into a (4, 4) matrix.

    Returns ``None`` if *raw_value* is missing or empty. Raises ``ValueError`` if
    *raw_value* does not contain exactly 16 finite floating-point numbers.
    Values are reshaped as ``(4, 4).T`` to match Elekta XVI column-major storage.
    """
    if raw_value is None or not raw_value.strip():
        return None

    tokens = raw_value.split()
    if len(tokens) != 16:
        raise ValueError(
            "Invalid [ALIGNMENT] onlinetoreftransformcorrection: "
            f"expected 16 whitespace-separated values, got {len(tokens)}"
        )

    try:
        values = np.array([float(token) for token in tokens], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(
            "Invalid [ALIGNMENT] onlinetoreftransformcorrection: "
            f"contains non-numeric value(s) in {raw_value!r}"
        ) from exc

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Invalid [ALIGNMENT] onlinetoreftransformcorrection: "
            "contains non-finite value(s) (NaN or Inf)"
        )

    return values.reshape(4, 4).T


def resolve_reference_ct_dir(
    recon_dir: Path,
    reference_cache_directory: str,
) -> Path:
    """Resolve the local reference CT folder relative to the patient directory."""
    recon_dir = Path(recon_dir)
    xvi_ct_folder = Path(reference_cache_directory.replace("\\", "/"))
    if ".." in xvi_ct_folder.parts or len(xvi_ct_folder.parts) < 2:
        raise ValueError("Invalid reference cache directory")
    parent_folder = xvi_ct_folder.parent.parent
    return recon_dir.parent.parent.parent / xvi_ct_folder.relative_to(parent_folder)


def parse_xvi_metadata(path: Path) -> XVIMetadata:
    """Parse Elekta XVI ``*.XVI`` and ``*.INI`` metadata files in *path*.

    Reads ``*.XVI`` first, then ``sorted(*.INI, reverse=True)`` using
    ``configparser.ConfigParser(interpolation=None)`` and ``latin1`` encoding.
    """
    recon_dir = Path(path)
    xvi_files = sorted(recon_dir.glob("*.XVI"))
    ini_files = sorted(recon_dir.glob("*.INI"), reverse=True)
    metadata_files = [*xvi_files, *ini_files]
    if not metadata_files:
        raise FileNotFoundError(
            f"No .XVI or .INI metadata files found in {recon_dir}"
        )

    parser = configparser.ConfigParser(interpolation=None, strict=False)
    for file_path in metadata_files:
        with file_path.open("r", encoding="latin1") as handle:
            parser.read_file(handle, source=str(file_path))

    patient_id = _get_required(parser, "IDENTIFICATION", "patientid", recon_dir)
    first_name = _get_optional(parser, "IDENTIFICATION", "firstname") or ""
    last_name = _get_optional(parser, "IDENTIFICATION", "lastname") or ""
    dob_str = _get_optional(parser, "IDENTIFICATION", "dob") or ""
    try:
        date_of_birth = datetime.strptime(dob_str, "%d.%m.%Y").date()
    except ValueError:
        # Keep the fork's fallback for de-identified scans.
        date_of_birth = date(1900, 1, 1)

    treatment_uid = _get_required(parser, "IDENTIFICATION", "treatmentuid", recon_dir)
    scan_uid = _get_required(parser, "IDENTIFICATION", "scanuid", recon_dir)

    recon_date = _get_required(
        parser, "RECONSTRUCTION", "reconstructiondate", recon_dir
    )
    recon_time = _get_required(
        parser, "RECONSTRUCTION", "reconstructiontime", recon_dir
    )
    try:
        reconstruction_datetime = datetime.strptime(
            f"{recon_date} {recon_time}", "%Y%m%d %H:%M:%S"
        )
    except ValueError as exc:
        raise ValueError(
            f"Invalid [RECONSTRUCTION] date/time in {recon_dir}: "
            f"{recon_date!r} {recon_time!r} (expected YYYYMMDD HH:MM:SS)"
        ) from exc

    level = _parse_number(
        _get_optional(parser, "REFERENCE", "reference1.level"),
        DEFAULT_REFERENCE_LEVEL,
        "[REFERENCE] reference1.level",
        recon_dir,
    )
    window = _parse_number(
        _get_optional(parser, "REFERENCE", "reference1.window"),
        DEFAULT_REFERENCE_WINDOW,
        "[REFERENCE] reference1.window",
        recon_dir,
    )

    align_section = f"{scan_uid}.ALIGN"
    rel_recon = _get_required(parser, align_section, "reconstruction", recon_dir)
    rel_recon_path = Path(rel_recon.replace("\\", "/"))
    if PureWindowsPath(rel_recon).anchor or ".." in rel_recon_path.parts:
        raise ValueError(
            f"Expected relative reconstruction filename in [{align_section}] "
            f"reconstruction, got {rel_recon!r}"
        )
    reconstruction_filename = recon_dir / rel_recon_path

    reference_cache_directory = _get_optional(
        parser, "XVI", "referencecachedirectory"
    )

    raw_alignment = _get_optional(
        parser, "ALIGNMENT", "onlinetoreftransformcorrection"
    )
    alignment_matrix = parse_alignment_matrix(raw_alignment)

    return XVIMetadata(
        patient_id=patient_id,
        first_name=first_name,
        last_name=last_name,
        date_of_birth=date_of_birth,
        treatment_uid=treatment_uid,
        scan_uid=scan_uid,
        reconstruction_datetime=reconstruction_datetime,
        reconstruction_filename=reconstruction_filename,
        reference_cache_directory=reference_cache_directory,
        level=level,
        window=window,
        alignment_matrix=alignment_matrix,
    )


def build_dicom_metadata(
    metadata: XVIMetadata,
    *,
    foruid: str = "",
    sex: str = "",
) -> dict[str, str]:
    """Build the DICOM metadata tag dictionary from parsed XVI metadata."""
    patient_name = f"{metadata.last_name.strip()}^{metadata.first_name.strip()}"
    modification_time = metadata.reconstruction_datetime.strftime("%H%M%S")
    modification_date = metadata.reconstruction_datetime.strftime("%Y%m%d")

    return {
        "0010|0020": metadata.patient_id,
        "0010|0010": patient_name,
        "0010|0030": metadata.date_of_birth.strftime("%Y%m%d"),
        "0010|0040": sex,
        "0018|5100": "HFS",
        "0020|000d": metadata.treatment_uid,
        "0020|000e": (
            f"1.2.826.0.1.3680043.2.1126.{modification_date}.1{modification_time}"
        ),
        "0020|0010": metadata.scan_uid,
        "0008|0021": modification_date,
        "0008|0031": modification_time,
        "0020|0052": foruid,
        "0008|0060": "CT",
        "0008|0008": "DERIVED\\SECONDARY",
        "0008|0070": "ELEKTA",
        "0008|0080": "XVI",
        "0008|1030": "XVI Reconstruct CBCT - XDRT conversion",
        "0008|103e": "XVI Reconstruct CBCT - XDRT conversion",
        "0028|1050": str(metadata.level - 1024),
        "0028|1051": str(metadata.window),
        "0028|1052": "-1024",
        "0028|1053": "1",
        "0028|1054": "HU",
    }
