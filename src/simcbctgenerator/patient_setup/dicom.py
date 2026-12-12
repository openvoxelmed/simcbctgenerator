"""Discover planning CT series and explicitly referenced radiotherapy objects."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError
import SimpleITK as sitk


@dataclass(frozen=True)
class DicomCase:
    series_uid: str
    struct_uid: str | None
    plan_uid: str | None
    slices: tuple[Path, ...]
    structure: Path | None
    plan: Path | None


def _references(ds):
    series = set()
    images = set()
    for frame in ds.get("ReferencedFrameOfReferenceSequence", []):
        for study in frame.get("RTReferencedStudySequence", []):
            for ref in study.get("RTReferencedSeriesSequence", []):
                series.add(ref.SeriesInstanceUID)
                images.update(
                    i.ReferencedSOPInstanceUID
                    for i in ref.get("ContourImageSequence", [])
                )
    for roi in ds.get("ROIContourSequence", []):
        for contour in roi.get("ContourSequence", []):
            images.update(
                i.ReferencedSOPInstanceUID
                for i in contour.get("ContourImageSequence", [])
            )
    return series, images


def discover_dicom(folder: str | Path) -> list[DicomCase]:
    """Index without pixel data. A study or frame UID alone never establishes a link."""
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(root)
    series = defaultdict(dict)
    objects = {}
    structs = defaultdict(list)
    plans = defaultdict(list)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except InvalidDicomError:
            continue
        if ds.get("Modality") not in {"CT", "RTSTRUCT", "RTPLAN"} or not ds.get(
            "SOPInstanceUID"
        ):
            continue
        uid = ds.SOPInstanceUID
        if uid in objects:
            previous = objects[uid][1]
            if any(
                previous.get(k) != ds.get(k)
                for k in (
                    "PatientID",
                    "SeriesInstanceUID",
                    "Modality",
                    "ImagePositionPatient",
                )
            ):
                raise ValueError(f"Conflicting DICOM instances for {uid}")
            continue
        objects[uid] = path, ds
        if ds.Modality == "CT":
            series[ds.SeriesInstanceUID][uid] = path
        elif ds.Modality == "RTPLAN":
            for ref in ds.get("ReferencedStructureSetSequence", []):
                plans[ref.ReferencedSOPInstanceUID].append(uid)

    for uid, (_, ds) in objects.items():
        if ds.Modality != "RTSTRUCT":
            continue
        targets, images = _references(ds)
        for sop in images:
            if sop in objects and objects[sop][1].Modality == "CT":
                targets.add(objects[sop][1].SeriesInstanceUID)
        for target in targets.intersection(series):
            if len(targets) != 1 or not images.issubset(series[target]):
                raise ValueError(
                    f"RTSTRUCT {uid} references multiple or incomplete image series"
                )
            structs[target].append(uid)

    cases = []
    for sid, files in series.items():
        for struct in structs[sid] or [None]:
            for plan in plans[struct] or [None]:
                headers = [objects[sop][1] for sop in [*files, struct, plan] if sop]
                for field in ("PatientID", "FrameOfReferenceUID"):
                    values = {h.get(field) for h in headers if h.get(field)}
                    if field == "FrameOfReferenceUID" and struct:
                        rt = objects[struct][1]
                        values.update(
                            f.FrameOfReferenceUID
                            for f in rt.get("ReferencedFrameOfReferenceSequence", [])
                        )
                        values.update(
                            r.ReferencedFrameOfReferenceUID
                            for r in rt.get("StructureSetROISequence", [])
                            if r.get("ReferencedFrameOfReferenceUID")
                        )
                    if len(values) > 1:
                        raise ValueError(f"Inconsistent {field} for CT {sid}")
                cases.append(
                    DicomCase(
                        sid,
                        struct,
                        plan,
                        tuple(files.values()),
                        objects[struct][0] if struct else None,
                        objects[plan][0] if plan else None,
                    )
                )
    return cases


def select_case(folder, series_uid=None, struct_uid=None, plan_uid=None):
    cases = [
        c
        for c in discover_dicom(folder)
        if (series_uid is None or c.series_uid == series_uid)
        and (struct_uid is None or c.struct_uid == struct_uid)
        and (plan_uid is None or c.plan_uid == plan_uid)
    ]
    if not cases:
        raise ValueError("No matching CT and DICOM references found")
    if len(cases) > 1:
        choices = [(c.series_uid, c.struct_uid, c.plan_uid) for c in cases]
        raise ValueError(
            f"Ambiguous DICOM selection. Specify series_uid, struct_uid or plan_uid from {choices}"
        )
    return cases[0]


def read_ct(case):
    """Sort classic CT slices by physical location, including across subfolders."""
    slices = [(p, pydicom.dcmread(p, stop_before_pixels=True)) for p in case.slices]
    ref = slices[0][1]
    if len(slices) < 2 or any(int(d.get("NumberOfFrames", 1)) != 1 for _, d in slices):
        raise ValueError("Expected multiple single-frame CT slices")
    orientation = np.asarray(ref.ImageOrientationPatient, float)
    normal = np.cross(orientation[:3], orientation[3:])
    for _, ds in slices:
        if (
            ds.StudyInstanceUID != ref.StudyInstanceUID
            or ds.Rows != ref.Rows
            or ds.Columns != ref.Columns
            or not np.allclose(ds.ImageOrientationPatient, orientation, atol=1e-5)
            or not np.allclose(ds.PixelSpacing, ref.PixelSpacing)
        ):
            raise ValueError("Inconsistent CT slice geometry")
    slices.sort(key=lambda pair: np.dot(pair[1].ImagePositionPatient, normal))
    deltas = np.diff([d.ImagePositionPatient for _, d in slices], axis=0)
    spacing = np.median(deltas @ normal)
    if spacing <= 0 or not np.allclose(deltas, spacing * normal, atol=0.01):
        raise ValueError("Duplicate, tilted or irregularly spaced CT slices")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(p) for p, _ in slices])
    reader.SetOutputPixelType(sitk.sitkFloat32)
    image = sitk.DICOMOrient(reader.Execute(), "LPS")
    if not np.allclose(image.GetDirection(), np.eye(3).ravel(), atol=1e-5):
        raise ValueError("Resample oblique DICOM CT to an axis-aligned grid before use")
    return image


def plan_center(case):
    if not case.plan:
        return None
    plan = pydicom.dcmread(case.plan, stop_before_pixels=True)
    centers = [
        cp.IsocenterPosition
        for beam in plan.get("BeamSequence", [])
        for cp in beam.get("ControlPointSequence", [])
        if cp.get("IsocenterPosition")
    ]
    if not centers or not np.allclose(centers, centers[0], rtol=0, atol=0.01):
        raise ValueError("RTPLAN requires one unambiguous isocenter")
    return np.asarray(centers[0], float)


def read_masks(case, image, names):
    """Rasterize selected closed contours in physical coordinates on the CT grid."""
    if not case.structure:
        return {}, set()
    from DicomRTTool.ReaderWriter import DicomReaderWriter

    rt = pydicom.dcmread(case.structure, stop_before_pixels=True)
    rois = {
        r.ROINumber: r.ROIName.strip().lower()
        for r in rt.get("StructureSetROISequence", [])
    }
    reader = DicomReaderWriter(verbose=False)
    reader.dicom_handle = image
    reader.image_size_cols, reader.image_size_rows, depth = image.GetSize()
    result = {}
    for roi in rt.get("ROIContourSequence", []):
        name = rois.get(roi.ReferencedROINumber)
        if name not in names:
            continue
        mask = np.zeros(image.GetSize()[::-1], np.uint8)
        for contour in roi.get("ContourSequence", []):
            if contour.ContourGeometricType not in {
                "CLOSED_PLANAR",
                "CLOSEDPLANAR_XOR",
            }:
                continue
            points = reader.reshape_contour_data(contour.ContourData)
            if not (0 <= points[0, 2] < depth) or np.any(points[:, 2] != points[0, 2]):
                raise ValueError(f"Contour for {name} is outside the CT slice grid")
            reader.return_mask(mask, points, contour.ContourGeometricType)
        mask %= 2
        if mask.any():
            if name in result:
                raise ValueError(f"Ambiguous ROI name {name}")
            result[name] = sitk.GetImageFromArray(mask)
            result[name].CopyInformation(image)
    return result, set(rois.values())
