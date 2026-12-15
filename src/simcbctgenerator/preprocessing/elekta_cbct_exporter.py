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

from argparse import ArgumentParser
import logging
from pathlib import Path

import numpy as np
import pydicom
from scipy.spatial.transform import Rotation as R
import SimpleITK as sitk

from simcbctgenerator.preprocessing.xvi_metadata import (
    build_dicom_metadata,
    parse_xvi_metadata,
    resolve_reference_ct_dir,
)

logger = logging.getLogger(__name__)

SCAN_TO_DICOM = np.array([[0, 0, -1],[0, 1, 0],[1, 0, 0]])

def readDICOMImage(path: Path) -> tuple[sitk.Image, str, str]:
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(str(path))
    if not files:
        raise FileNotFoundError(f"No DICOM series found in {path}")
    header = pydicom.dcmread(files[0], stop_before_pixels=True)
    foruid = str(header[0x0020, 0x0052].value)
    sex = str(header[0x0010, 0x0040].value) if (0x0010, 0x0040) in header else ""
    reader.SetFileNames(files)
    img = reader.Execute()
    return img, foruid, sex

def eulerTransform(transMat, reference = None) -> sitk.Transform:
    # transMat (so3):
    # [ 1, -z,  y]
    # [ z,  1, -x]
    # [-y,  x,  1]

    rot = (transMat[:3,:3]@SCAN_TO_DICOM) # correct for orientation
    t = transMat[:3,3] * 10 # in mm

    rotation_center = (0, 0, 0)
    if reference is not None:
        rotation_center = reference.GetOrigin() + (np.array(reference.GetSize())/2)*reference.GetSpacing()
    theta_x, theta_y, theta_z = rot[2, 1], -rot[2, 0], rot[1, 0]#-rot[2, 0], rot[1, 0]
    rotInv = (R.from_euler('x', theta_x) *\
           R.from_euler('y', theta_y) *\
           R.from_euler('z', theta_z)).as_matrix().T
    tInv = np.round(- rotInv @ t, 2)
    return sitk.Euler3DTransform(rotation_center, -theta_x, -theta_y, -theta_z, tInv)

def resample(src, referenceImage, transform=None) -> sitk.Image:
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(referenceImage)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(-1024)
    if transform is not None:
        resampler.SetTransform(transform)
    return resampler.Execute(src)

def resample_to_spacing(image: sitk.Image, new_spacing: tuple = (1.0, 1.0, 4.0)) -> sitk.Image:
    """Resample image to specified spacing without reference image.

    Args:
        image: Input SimpleITK image
        new_spacing: Desired spacing in mm (x, y, z)

    Returns:
        Resampled image
    """
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    # Calculate new size based on spacing ratio
    new_size = [
        int(round(original_size[0] * (original_spacing[0] / new_spacing[0]))),
        int(round(original_size[1] * (original_spacing[1] / new_spacing[1]))),
        int(round(original_size[2] * (original_spacing[2] / new_spacing[2])))
    ]

    # Resample
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(-1024)#image.GetPixelIDValue())
    resampler.SetInterpolator(sitk.sitkLinear)

    return resampler.Execute(image)

def _format_ds(value: float) -> str:
    numeric = 0.0 if value == 0 else float(value)
    return f"{numeric:.8g}"


def write_dicom_series(
    image: sitk.Image,
    outputdir: Path,
    metadata: dict[str, str] | None = None,
    no_compression: bool = True,
) -> list[Path]:
    """Write a 3D SimpleITK image as a DICOM series with preserved metadata."""
    outputdir = Path(outputdir)
    outputdir.mkdir(parents=True, exist_ok=True)
    tags = dict(metadata or {})

    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    writer.SetUseCompression(not no_compression)

    if "0008|0005" not in tags and any(
        isinstance(value, str) and not value.isascii() for value in tags.values()
    ):
        tags["0008|0005"] = "ISO_IR 192"
    if "0008|0012" not in tags and tags.get("0008|0021"):
        tags["0008|0012"] = tags["0008|0021"]
    if "0008|0013" not in tags and tags.get("0008|0031"):
        tags["0008|0013"] = tags["0008|0031"]

    direction = image.GetDirection()
    orientation = (
        "\\".join(
            _format_ds(v)
            for v in (
                direction[0],
                direction[3],
                direction[6],
                direction[1],
                direction[4],
                direction[7],
            )
        )
        if len(direction) == 9
        else None
    )
    is_3d = image.GetDimension() >= 3
    slice_thickness = _format_ds(image.GetSpacing()[2]) if is_3d else None
    depth = image.GetDepth() if is_3d else 1

    written_files: list[Path] = []
    for i in range(depth):
        image_slice = image[:, :, i] if is_3d else sitk.Image(image)
        for tag, value in tags.items():
            if value is None:
                continue
            if tag == "0020|0052" and value == "":
                continue
            image_slice.SetMetaData(tag, str(value))

        if orientation is not None:
            image_slice.SetMetaData("0020|0037", orientation)
        if slice_thickness is not None:
            image_slice.SetMetaData("0018|0050", slice_thickness)
            image_slice.SetMetaData("0018|0088", slice_thickness)
        if is_3d:
            position = image.TransformIndexToPhysicalPoint((0, 0, i))
            image_slice.SetMetaData(
                "0020|0032", "\\".join(_format_ds(v) for v in position)
            )
            image_slice.SetMetaData("0020|1041", _format_ds(position[2]))

        image_slice.SetMetaData("0020|0013", str(i + 1))
        image_slice.SetMetaData("0008|0018", str(pydicom.uid.generate_uid()))

        slice_path = outputdir / f"{i:04d}.dcm"
        writer.SetFileName(str(slice_path))
        writer.Execute(image_slice)
        written_files.append(slice_path)

    return written_files


def get_sitk_image_from_xvi(
    path: Path,
    apply_correction: bool = False,
    return_transform: bool = False,
    spacing: tuple = (1.0, 1.0, 4.0),
) -> (
    tuple[sitk.Image | None, dict[str, str] | None]
    | tuple[sitk.Image | None, dict[str, str] | None, sitk.Transform | None]
):
    path = Path(path)
    if not list(path.glob("*.SCAN")):
        logger.warning(f"No scan found in {path}")
        if return_transform:
            return None, None, None
        return None, None

    metadata = parse_xvi_metadata(path)

    transform = None
    if apply_correction or return_transform:
        if metadata.alignment_matrix is None:
            raise ValueError(
                f"Missing [ALIGNMENT] onlinetoreftransformcorrection in {path}; "
                "cannot satisfy apply_correction or return_transform without a valid alignment matrix."
            )
        transform = eulerTransform(metadata.alignment_matrix)

    ct_image = None
    foruid = ""
    sex = ""
    if metadata.reference_cache_directory is not None:
        ct_folder = resolve_reference_ct_dir(path, metadata.reference_cache_directory)
        if apply_correction or ct_folder.is_dir():
            ct_image, foruid, sex = readDICOMImage(ct_folder)
    elif apply_correction:
        raise ValueError(
            f"Missing [XVI] referencecachedirectory in {path}; "
            "reference CT is required when apply_correction=True."
        )

    dicom_dict = build_dicom_metadata(metadata, foruid=foruid, sex=sex)

    try:
        from xdrt import read_as_simpleitk, xdr_reader
    except ImportError as exc:
        raise ImportError(
            "Reading native XVI files requires the xvi extra (uv sync --extra xvi)"
        ) from exc

    filename = metadata.reconstruction_filename
    if not filename.is_file():
        raise FileNotFoundError(f"XVI reconstruction file not found: {filename}")

    # Read the XDR file
    xdr_image = xdr_reader.read(filename, stop_before_data=False)
    # Upstream XDRT permits a default orientation. The simulator requires
    # the recorded scanner geometry, independently of the online correction.
    affine = getattr(xdr_image.header, "scan_to_siddon", None)
    if affine is None or not np.isfinite(affine).all():
        raise ValueError("Missing or invalid ScanToSiddon in XVI scan header")
    # PyPI XDRT has no clip keyword. Clip before converting signed data to uint16.
    xdr_image.data = np.maximum(xdr_image.data, 0)
    xdr_image = xdr_reader.postprocess_xdr_image(
        xdr_image, temporal_average=None, slope=None, intercept=None, cast="uint16"
    )
    sitk_image = read_as_simpleitk(xdr_image, lps_orientation=True, save_header=True)

    if apply_correction:
        resampled_image = resample(sitk_image, ct_image, transform)
    else:
        resampled_image = resample_to_spacing(sitk_image, new_spacing=tuple(spacing))

    corrected_image = sitk.GetImageFromArray(
        sitk.GetArrayFromImage(resampled_image).astype(np.int16) - 1024
    )
    corrected_image.CopyInformation(resampled_image)
    corrected_image.EraseMetaData("0028|1054")
    if return_transform:
        return corrected_image, dicom_dict, transform
    return corrected_image, dicom_dict


def storeXDRasDICOM(
    path: Path,
    outputdir: Path,
    apply_correction: bool = False,
) -> sitk.Image | None:
    sitk_image, dicom_dict = get_sitk_image_from_xvi(
        path, apply_correction=apply_correction
    )

    if sitk_image is None:
        return None

    write_dicom_series(sitk_image, outputdir, metadata=dicom_dict, no_compression=True)
    return sitk_image



def load_patient_list(path:str)-> np.ndarray:

    if Path(path).exists():
        with Path(path).open('r') as f:
            paths = [line.strip().split(',') for line in f.readlines()]
        return np.array(paths) # prevents array to be non iterable in case of one patient
    raise FileNotFoundError()

def run(patient_list, datadir, outdir, apply_correction, overwrite):
    from simcbctgenerator.preprocessing.data_manager import recurse_folders

    paths = []
    patient_list = load_patient_list(patient_list)
    recurse_folders(datadir, paths)
    ids = list(map(lambda x: x.name.split('_')[1],paths))
    patient_paths_list = [(x,v) for (x,v) in zip(ids,paths)]
    patient_paths = {}
    for id, patient_path in patient_paths_list:
        if patient_paths.get(id, None) is not None:
            patient_paths[id].append(patient_path)
        else:
            patient_paths[id] = [patient_path]

    for cdl_id, patient_id in patient_list:
        if patient_id not in patient_paths.keys():
            logger.warning(f"Patient {patient_id} not found in {datadir}")
            continue

        for patient_path in patient_paths[patient_id]:
            patientdir = patient_path / 'IMAGES'
            for scan in patientdir.iterdir():
                if (outdir/cdl_id/scan.name).exists() and not overwrite:
                    logger.info(f"{outdir/cdl_id/scan.name} already exists")
                    continue
                elif (outdir/cdl_id/scan.name).exists() and overwrite:
                    logger.info(f"{outdir/cdl_id/scan.name} already exists")
                    for file in (outdir/cdl_id/scan.name).iterdir():
                       file.unlink()
                recon = scan / 'Reconstruction'
                storeXDRasDICOM(recon, outdir/cdl_id/scan.name, apply_correction=apply_correction)
            logger.info(f"successfully exported {patient_id} to {outdir/cdl_id} from {patient_path}")
    return

def getArgs():

    parser = ArgumentParser("XVI to dicom exporter")
    parser.add_argument('--patient_list', type=str, default='./lists/cdl001-032.txt')#required=True)
    parser.add_argument('--datadir', type=Path, default='/mnt/g/')#require=True)
    parser.add_argument('--outdir', type=Path, default='/mnt/d/export_cdl/')
    parser.add_argument('--apply_correction', action="store_true", help="apply clinical transform")
    parser.add_argument('--overwrite', action="store_true", help="overwrites images stored")

    args = parser.parse_args().__dict__
    return args

if __name__ == "__main__":

    args = getArgs()
    logger.info(f"Arguments: {args}")
    run(**args)
