from datetime import date, datetime
from pathlib import Path
import sys
import types

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
import pytest
from scipy.spatial.transform import Rotation as R
import SimpleITK as sitk

from simcbctgenerator.preprocessing.elekta_cbct_exporter import (
    SCAN_TO_DICOM,
    eulerTransform,
    get_sitk_image_from_xvi,
    storeXDRasDICOM,
)
from simcbctgenerator.preprocessing.xvi_metadata import (
    build_dicom_metadata,
    parse_alignment_matrix,
    parse_xvi_metadata,
    resolve_reference_ct_dir,
)


def _format_column_major_matrix(matrix: np.ndarray) -> str:
    """Serialize a 4x4 matrix in Elekta XVI column-major (transposed) order."""
    return " ".join(f"{val:.8f}" for val in matrix.T.ravel())


def _write_synthetic_ct_series(ct_dir: Path, frame_uid: str, sex: str = "O") -> None:
    ct_dir.mkdir(parents=True, exist_ok=True)
    study_uid = generate_uid()
    series_uid = generate_uid()
    for idx in range(3):
        slice_path = ct_dir / f"ct_{idx:02d}.dcm"
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(slice_path), {}, file_meta=meta, preamble=bytes(128))
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.PatientID = "SYNTH-001"
        ds.PatientSex = sex
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [-4.0, -4.0, -4.0 + idx * 2.0]
        ds.InstanceNumber = idx + 1
        ds.Rows = 8
        ds.Columns = 8
        ds.PixelSpacing = [1.0, 1.0]
        ds.SliceThickness = 2.0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept = -1000
        ds.RescaleSlope = 1
        ds.PixelData = np.full((8, 8), 1000 + idx, dtype=np.int16).tobytes()
        ds.save_as(slice_path)


def _install_fake_xdrt(monkeypatch: pytest.MonkeyPatch, calls: list[str] | None = None):
    """Register a minimal fake xdrt exposing only published PyPI 0.2.2.dev0 symbols."""
    recorded = calls if calls is not None else []
    xdrt_mod = types.ModuleType("xdrt")
    xdr_reader_mod = types.ModuleType("xdrt.xdr_reader")

    def read(filename, stop_before_data=False):
        assert Path(filename).is_file()
        assert stop_before_data is False
        recorded.append("read")
        return types.SimpleNamespace(header=types.SimpleNamespace(scan_to_siddon=np.eye(4)), data=np.array([-5, 1024]))

    def postprocess_xdr_image(
        xdr_image,
        temporal_average=None,
        slope=None,
        intercept=None,
        cast="uint16",
    ):
        assert cast == "uint16"
        assert xdr_image.data.min() == 0
        recorded.append("postprocess")
        return xdr_image

    def read_as_simpleitk(xdr_image, lps_orientation=True, save_header=True):
        assert lps_orientation is True
        assert save_header is True
        recorded.append("read_as_simpleitk")
        arr = np.full((4, 8, 8), 1024, dtype=np.uint16)
        arr[1, 3:5, 3:5] = 1524  # +500 HU after subtracting 1024
        img = sitk.GetImageFromArray(arr)
        img.SetSpacing((1.0, 1.0, 2.0))
        img.SetOrigin((-4.0, -4.0, -4.0))
        img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        return img

    xdr_reader_mod.read = read
    xdr_reader_mod.postprocess_xdr_image = postprocess_xdr_image
    xdrt_mod.xdr_reader = xdr_reader_mod
    xdrt_mod.read_as_simpleitk = read_as_simpleitk

    monkeypatch.setitem(sys.modules, "xdrt", xdrt_mod)
    monkeypatch.setitem(sys.modules, "xdrt.xdr_reader", xdr_reader_mod)
    monkeypatch.delitem(sys.modules, "xdrt.xvi_reader", raising=False)
    monkeypatch.delitem(sys.modules, "xdrt.cli", raising=False)
    monkeypatch.delitem(sys.modules, "xdrt.cli.utils", raising=False)


def _write_synthetic_xvi_dir(
    recon_dir: Path,
    *,
    scan_uid: str = "SYNTH-SCAN-01",
    treatment_uid: str = "1.2.826.0.1.3680043.8.498.10001",
    alignment_raw: str | None = None,
    include_alignment_section: bool = True,
    include_reference_section: bool = True,
    reference_cache_dir: str | None = None,
    create_scan_file: bool = True,
) -> Path:
    recon_dir.mkdir(parents=True, exist_ok=True)
    scan_name = "synthetic_recon.SCAN"
    if create_scan_file:
        (recon_dir / scan_name).write_bytes(b"SYNTHETIC_XDR")

    xvi_lines = [
        "[IDENTIFICATION]",
        "PatientID=SYNTH-001",
        "FirstName=SynthFirst",
        "LastName=SynthLast",
        "DOB=15.03.1980",
        f"TreatmentUID={treatment_uid}",
        f"ScanUID={scan_uid}",
        "",
        "[RECONSTRUCTION]",
        "ReconstructionDate=20260405",
        "ReconstructionTime=08:09:10",
        "",
        f"[{scan_uid}.ALIGN]",
        f"Reconstruction={scan_name}",
    ]
    if reference_cache_dir is not None:
        xvi_lines.extend(
            [
                "",
                "[XVI]",
                f"ReferenceCacheDirectory={reference_cache_dir}",
            ]
        )
    if include_reference_section:
        xvi_lines.extend(
            [
                "",
                "[REFERENCE]",
                "Reference1.Level=1200",
                "Reference1.Window=600",
            ]
        )
    if include_alignment_section:
        xvi_lines.extend(
            [
                "",
                "[ALIGNMENT]",
                f"OnlineToRefTransformCorrection={alignment_raw or ''}",
            ]
        )

    (recon_dir / "scan.INI").write_text("\n".join(xvi_lines) + "\n", encoding="latin1")
    return recon_dir


def test_parse_xvi_metadata_precedence_latin1_and_interpolation(tmp_path):
    recon_dir = tmp_path / "patient_synth" / "IMAGES" / "scan_01" / "Reconstruction"
    recon_dir.mkdir(parents=True)

    # *.XVI is read first (lowest precedence), then sorted *.INI in reverse order
    # (b.INI overrides *.XVI; a.INI overrides both b.INI and *.XVI).
    xvi_content = (
        "[IDENTIFICATION]\n"
        "PatientID=FROM-XVI\n"
        "FirstName=BaseFirst\n"
        "LastName=BaseLast\n"
        "DOB=01.02.1975\n"
        "TreatmentUID=1.2.826.0.1.3680043.8.498.20001\n"
        "ScanUID=SCAN-BASE\n"
        "[RECONSTRUCTION]\n"
        "ReconstructionDate=20260101\n"
        "ReconstructionTime=01:02:03\n"
        "[XVI]\n"
        "ReferenceCacheDirectory=C:\\XVI\\100%cache\\patient_synth\\CT_SET\\ref_01\n"
    )
    (recon_dir / "base.XVI").write_bytes(xvi_content.encode("latin1"))

    b_ini = (
        "[IDENTIFICATION]\n"
        "PatientID=FROM-B-INI\n"
        "FirstName=T\xf6stFirst\n"  # latin1 ö
        "LastName=FROM-B-LAST\n"
        "ScanUID=SCAN-B\n"
        "[RECONSTRUCTION]\n"
        "ReconstructionDate=20260405\n"
        "ReconstructionTime=12:34:56\n"
        "[REFERENCE]\n"
        "Reference1.Level=1100\n"
        "Reference1.Window=450\n"
    )
    (recon_dir / "b.INI").write_bytes(b_ini.encode("latin1"))

    a_ini = (
        "[IDENTIFICATION]\n"
        "PatientID=FROM-A-INI\n"
        "LastName=T\xe4stLast%1\n"  # latin1 ä + literal '%' verifying interpolation=None
        "ScanUID=SCAN-A\n"
        "[SCAN-A.ALIGN]\n"
        "Reconstruction=sub\\recon_a.SCAN\n"
    )
    (recon_dir / "a.INI").write_bytes(a_ini.encode("latin1"))

    meta = parse_xvi_metadata(recon_dir)
    assert meta.patient_id == "FROM-A-INI"
    assert meta.first_name == "T\xf6stFirst"
    assert meta.last_name == "T\xe4stLast%1"
    assert meta.date_of_birth == date(1975, 2, 1)
    assert meta.treatment_uid == "1.2.826.0.1.3680043.8.498.20001"
    assert meta.scan_uid == "SCAN-A"
    assert meta.reconstruction_datetime == datetime(2026, 4, 5, 12, 34, 56)
    assert meta.level == 1100
    assert meta.window == 450
    assert meta.reconstruction_filename == recon_dir / "sub" / "recon_a.SCAN"
    assert (
        meta.reference_cache_directory
        == "C:\\XVI\\100%cache\\patient_synth\\CT_SET\\ref_01"
    )
    assert resolve_reference_ct_dir(
        recon_dir, meta.reference_cache_directory
    ) == tmp_path / "patient_synth" / "CT_SET" / "ref_01"


def test_parse_xvi_metadata_reference_defaults(tmp_path):
    recon_dir = _write_synthetic_xvi_dir(
        tmp_path / "recon",
        include_reference_section=False,
        include_alignment_section=False,
    )
    meta = parse_xvi_metadata(recon_dir)
    assert meta.level == 1000
    assert meta.window == 500
    assert meta.alignment_matrix is None

    dicom_dict = build_dicom_metadata(meta, foruid="1.2.3.4", sex="O")
    assert dicom_dict["0028|1050"] == "-24"
    assert dicom_dict["0028|1051"] == "500"
    assert dicom_dict["0010|0030"] == "19800315"
    assert dicom_dict["0008|0021"] == "20260405"
    assert dicom_dict["0008|0031"] == "080910"
    assert dicom_dict["0020|000e"] == "1.2.826.0.1.3680043.2.1126.20260405.1080910"


def test_alignment_matrix_transpose_and_euler_transform(tmp_path):
    # Construct a non-symmetric 4x4 homogeneous transform with small angles and cm shift.
    target_rot = R.from_euler("xyz", [0.02, -0.03, 0.04]).as_matrix()
    expected_mat = np.eye(4, dtype=np.float64)
    expected_mat[:3, :3] = target_rot @ SCAN_TO_DICOM.T
    expected_mat[:3, 3] = np.array([1.25, -2.5, 0.75])

    # Write in column-major (transposed) order with mixed whitespace.
    tokens = [f"{v:.8f}" for v in expected_mat.T.ravel()]
    raw_alignment = "  ".join(tokens[:8]) + "\t\n  " + " ".join(tokens[8:])

    recon_dir = _write_synthetic_xvi_dir(
        tmp_path / "recon",
        alignment_raw=raw_alignment,
    )
    meta = parse_xvi_metadata(recon_dir)
    assert meta.alignment_matrix is not None
    np.testing.assert_allclose(meta.alignment_matrix, expected_mat, atol=1e-8)

    # Verify transpose was actually applied: translation is in column 3, not row 3.
    np.testing.assert_allclose(meta.alignment_matrix[:3, 3], [1.25, -2.5, 0.75])
    np.testing.assert_allclose(meta.alignment_matrix[3, :3], [0.0, 0.0, 0.0])

    # Verify eulerTransform matches expected math and differs from untransposed matrix.
    transform = eulerTransform(meta.alignment_matrix)
    untransposed_transform = eulerTransform(meta.alignment_matrix.T)
    assert not np.allclose(
        transform.GetTranslation(), untransposed_transform.GetTranslation()
    )
    np.testing.assert_allclose(untransposed_transform.GetTranslation(), [0.0, 0.0, 0.0])

    rot = expected_mat[:3, :3] @ SCAN_TO_DICOM
    theta_x, theta_y, theta_z = rot[2, 1], -rot[2, 0], rot[1, 0]
    rot_inv = (
        R.from_euler("x", theta_x)
        * R.from_euler("y", theta_y)
        * R.from_euler("z", theta_z)
    ).as_matrix().T
    expected_t_inv = np.round(-rot_inv @ (expected_mat[:3, 3] * 10.0), 2)

    assert transform.GetAngleX() == pytest.approx(-theta_x, abs=1e-7)
    assert transform.GetAngleY() == pytest.approx(-theta_y, abs=1e-7)
    assert transform.GetAngleZ() == pytest.approx(-theta_z, abs=1e-7)
    np.testing.assert_allclose(transform.GetTranslation(), expected_t_inv, atol=1e-6)


def test_alignment_units_cm_to_mm(tmp_path):
    # Pure translation in cm with zero DICOM rotation (rot = SCAN_TO_DICOM.T @ SCAN_TO_DICOM = I).
    mat_1x = np.eye(4, dtype=np.float64)
    mat_1x[:3, :3] = SCAN_TO_DICOM.T
    mat_1x[:3, 3] = np.array([1.25, -2.5, 0.75])  # cm

    mat_2x = mat_1x.copy()
    mat_2x[:3, 3] = mat_1x[:3, 3] * 2.0  # cm

    dir_1x = _write_synthetic_xvi_dir(
        tmp_path / "recon_1x",
        alignment_raw=_format_column_major_matrix(mat_1x),
    )
    dir_2x = _write_synthetic_xvi_dir(
        tmp_path / "recon_2x",
        alignment_raw=_format_column_major_matrix(mat_2x),
    )

    t_1x = eulerTransform(parse_xvi_metadata(dir_1x).alignment_matrix)
    t_2x = eulerTransform(parse_xvi_metadata(dir_2x).alignment_matrix)

    assert t_1x.GetAngleX() == pytest.approx(0.0, abs=1e-12)
    assert t_1x.GetAngleY() == pytest.approx(0.0, abs=1e-12)
    assert t_1x.GetAngleZ() == pytest.approx(0.0, abs=1e-12)
    # 1.25 cm -> 12.5 mm, negated by tInv = -rotInv @ t
    np.testing.assert_allclose(t_1x.GetTranslation(), [-12.5, 25.0, -7.5], atol=1e-6)
    np.testing.assert_allclose(t_2x.GetTranslation(), [-25.0, 50.0, -15.0], atol=1e-6)


@pytest.mark.parametrize(
    "bad_raw",
    [
        "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0",  # 15 values
        "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0",  # 17 values
        "1 0 0 0 0 1 0 0 0 0 1 0 bad 0 0 1",  # non-numeric
        "1 0 0 0 0 1 0 0 0 0 1 0 nan 0 0 1",  # NaN
        "1 0 0 0 0 1 0 0 0 0 1 0 inf 0 0 1",  # Inf
        "1 0 0 0 0 1 0 0 0 0 1 0 -inf 0 0 1",  # -Inf
    ],
)
def test_invalid_alignment_matrix_raises(tmp_path, bad_raw):
    with pytest.raises(ValueError, match="onlinetoreftransformcorrection"):
        parse_alignment_matrix(bad_raw)

    recon_dir = _write_synthetic_xvi_dir(tmp_path / "recon", alignment_raw=bad_raw)
    with pytest.raises(ValueError, match="onlinetoreftransformcorrection"):
        get_sitk_image_from_xvi(recon_dir, apply_correction=True)
    with pytest.raises(ValueError, match="onlinetoreftransformcorrection"):
        get_sitk_image_from_xvi(recon_dir, apply_correction=False, return_transform=True)


def test_missing_alignment_matrix_fails_for_correction_or_transform(tmp_path, monkeypatch):
    _install_fake_xdrt(monkeypatch)
    for name, include_section in [("no_section", False), ("empty_value", True)]:
        recon_dir = _write_synthetic_xvi_dir(
            tmp_path / name,
            include_alignment_section=include_section,
            alignment_raw="",
        )
        assert parse_xvi_metadata(recon_dir).alignment_matrix is None

        with pytest.raises(ValueError, match="onlinetoreftransformcorrection"):
            get_sitk_image_from_xvi(recon_dir, apply_correction=True)
        with pytest.raises(ValueError, match="onlinetoreftransformcorrection"):
            get_sitk_image_from_xvi(
                recon_dir, apply_correction=False, return_transform=True
            )
        with pytest.raises(ValueError, match="onlinetoreftransformcorrection"):
            get_sitk_image_from_xvi(
                recon_dir, apply_correction=True, return_transform=True
            )


def test_raw_uncorrected_read_possible_without_alignment_matrix(tmp_path, monkeypatch):
    calls: list[str] = []
    _install_fake_xdrt(monkeypatch, calls)

    recon_dir = _write_synthetic_xvi_dir(
        tmp_path / "patient_raw" / "IMAGES" / "scan_01" / "Reconstruction",
        include_alignment_section=False,
        include_reference_section=False,
    )
    image, dicom_dict = get_sitk_image_from_xvi(
        recon_dir,
        apply_correction=False,
        return_transform=False,
        spacing=(2.0, 2.0, 2.0),
    )

    assert calls == ["read", "postprocess", "read_as_simpleitk"]
    assert image.GetPixelID() == sitk.sitkInt16
    assert image.GetSpacing() == pytest.approx((2.0, 2.0, 2.0))
    arr = sitk.GetArrayFromImage(image)
    assert arr.min() == 0  # 1024 - 1024
    assert arr.max() > 0
    assert dicom_dict["0010|0020"] == "SYNTH-001"
    assert dicom_dict["0028|1050"] == "-24"
    assert dicom_dict["0028|1051"] == "500"


def test_corrected_read_and_store_xdr_as_dicom_roundtrip(tmp_path, monkeypatch):
    _install_fake_xdrt(monkeypatch)
    patient_dir = tmp_path / "patient_synth"
    ct_dir = patient_dir / "CT_SET" / "ref_01"
    frame_uid = generate_uid()
    _write_synthetic_ct_series(ct_dir, frame_uid=frame_uid, sex="O")

    alignment = np.eye(4, dtype=np.float64)
    alignment[:3, :3] = SCAN_TO_DICOM.T
    alignment[:3, 3] = np.array([0.2, -0.3, 0.1])  # cm -> (-2, 3, -1) mm

    treatment_uid = "1.2.826.0.1.3680043.8.498.30001"
    scan_uid = "SYNTH-SCAN-02"
    recon_dir = _write_synthetic_xvi_dir(
        patient_dir / "IMAGES" / "scan_01" / "Reconstruction",
        scan_uid=scan_uid,
        treatment_uid=treatment_uid,
        alignment_raw=_format_column_major_matrix(alignment),
        reference_cache_dir="D:\\XVI\\patient_synth\\CT_SET\\ref_01",
    )

    corrected_image, dicom_dict, transform = get_sitk_image_from_xvi(
        recon_dir,
        apply_correction=True,
        return_transform=True,
    )
    assert corrected_image.GetSize() == (8, 8, 3)
    assert corrected_image.GetSpacing() == pytest.approx((1.0, 1.0, 2.0))
    assert corrected_image.GetOrigin() == pytest.approx((-4.0, -4.0, -4.0))
    assert dicom_dict["0020|0052"] == frame_uid
    assert dicom_dict["0010|0040"] == "O"
    assert dicom_dict["0028|1050"] == "176"
    assert dicom_dict["0028|1051"] == "600"
    assert dicom_dict["0028|1052"] == "-1024"
    assert dicom_dict["0028|1053"] == "1"
    assert dicom_dict["0028|1054"] == "HU"
    assert dicom_dict["0008|0008"] == "DERIVED\\SECONDARY"
    np.testing.assert_allclose(transform.GetTranslation(), [-2.0, 3.0, -1.0], atol=1e-6)

    out_dir = tmp_path / "dicom_out"
    storeXDRasDICOM(recon_dir, out_dir, apply_correction=True)

    dcm_files = sorted(out_dir.glob("*.dcm"))
    assert len(dcm_files) == 3

    datasets = [pydicom.dcmread(dcm_file) for dcm_file in dcm_files]
    assert len({ds.SOPInstanceUID for ds in datasets}) == 3

    for idx, ds in enumerate(datasets):
        assert ds.PatientID == "SYNTH-001"
        assert str(ds.PatientName) == "SynthLast^SynthFirst"
        assert ds.PatientBirthDate == "19800315"
        assert ds.PatientSex == "O"
        assert ds.PatientPosition == "HFS"
        assert ds.StudyInstanceUID == treatment_uid
        assert ds.SeriesInstanceUID == "1.2.826.0.1.3680043.2.1126.20260405.1080910"
        assert ds.StudyID == scan_uid
        assert ds.SeriesDate == "20260405"
        assert ds.SeriesTime == "080910"
        assert ds.FrameOfReferenceUID == frame_uid
        assert ds.Modality == "CT"
        assert ds.Manufacturer == "ELEKTA"
        assert ds.InstitutionName == "XVI"
        assert ds.StudyDescription == "XVI Reconstruct CBCT - XDRT conversion"
        assert ds.SeriesDescription == "XVI Reconstruct CBCT - XDRT conversion"
        assert float(ds.WindowCenter) == pytest.approx(176.0)
        assert float(ds.WindowWidth) == pytest.approx(600.0)
        assert int(ds.InstanceNumber) == idx + 1
        np.testing.assert_allclose(
            [float(v) for v in ds.ImagePositionPatient],
            [-4.0, -4.0, -4.0 + idx * 2.0],
            atol=1e-5,
        )
        np.testing.assert_allclose(
            [float(v) for v in ds.ImageOrientationPatient],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            atol=1e-5,
        )
        assert float(ds.SliceThickness) == pytest.approx(2.0)

    reader = sitk.ImageSeriesReader()
    series_files = reader.GetGDCMSeriesFileNames(str(out_dir))
    assert len(series_files) == 3
    reader.SetFileNames(series_files)
    roundtrip = reader.Execute()
    assert roundtrip.GetSize() == (8, 8, 3)
    assert roundtrip.GetSpacing() == pytest.approx((1.0, 1.0, 2.0))
    assert roundtrip.GetOrigin() == pytest.approx((-4.0, -4.0, -4.0))


def test_published_xdrt_scan_to_regression(tmp_path):
    """Use a real AVS binary payload, including signed intensities and both matrices."""
    pytest.importorskip("xdrt")
    from simcbctgenerator import RegressionPipeline
    from simcbctgenerator.cli.simulate import main
    from simcbctgenerator.patient_setup.loaders import XVIPatientLoader

    alignment = np.eye(4)
    alignment[:3, :3] = SCAN_TO_DICOM.T
    alignment[0, 3] = 0.2
    recon = _write_synthetic_xvi_dir(
        tmp_path / "scans" / "1" / "Reconstruction",
        alignment_raw=_format_column_major_matrix(alignment),
    )
    header = (
        "# AVS field file\nndim=3\ndim1=16\ndim2=16\ndim3=8\n"
        "veclen=1\ndata=xdr_short\nfield=uniform\n"
        "#$$ScanToSiddon=1 0 0 0 0 0 -1 0 0 1 0 0 0 0 0 1\n\f\f"
    )
    data = np.full((8, 16, 16), 1024, dtype=">i2")
    data[2, 4, 6] = 1524
    data[0, 0, 0] = -12
    extents = np.array([0, 1.5, 0, 1.5, 0, 2.8], dtype=">f4")
    scan = recon / "synthetic_recon.SCAN"
    scan.write_bytes(header.encode() + data.tobytes() + extents.tobytes())

    patient = types.SimpleNamespace(cbct_dir=tmp_path / "scans", id="synthetic")
    loader = XVIPatientLoader()
    raw = loader.load_cbct(patient, apply_correction=False)
    assert set(raw) == {"img"}
    loaded = loader.load_cbct(patient, apply_correction=False, return_transform=True)
    cbct = loaded["img"]
    assert cbct.GetSpacing() == pytest.approx((1, 1, 4))
    assert cbct[6, 4, 2] == 500
    assert cbct[0, 0, 0] == -1024
    assert loaded["transform"].GetTranslation() == pytest.approx((-2, 0, 0))

    ct = sitk.Image(cbct.GetSize(), sitk.sitkInt16)
    ct.CopyInformation(cbct)
    ct[8, 4, 2] = 500
    result = RegressionPipeline(use_rigid=False).run(
        ct, tmp_path / "api", cbct, xvi_transform=loaded["transform"],
        crop_to_fov=False, cbct_background=-1024,
    )
    assert result["registered_ct"][6, 4, 2] == 500
    assert result["registered_ct"][8, 4, 2] == 0
    sitk.WriteImage(ct, str(tmp_path / "ct.mha"))
    main(["register", str(tmp_path / "ct.mha"), str(recon), str(tmp_path / "cli"),
          "--xvi", "--no-rigid", "--cbct-background", "-1024"])
    registered = sitk.ReadImage(str(tmp_path / "cli" / "registered_ct.mha"))
    assert registered[6, 4, 2] == 500
