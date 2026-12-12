from types import SimpleNamespace
import numpy as np
import pytest
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import (
    CTImageStorage,
    RTPlanStorage,
    RTStructureSetStorage,
    ExplicitVRLittleEndian,
    generate_uid,
)
from simcbctgenerator import (
    Patient,
    discover_dicom,
    ReconstructionPipeline,
    ProjectionPipeline,
)
from simcbctgenerator.generate_4d_ct import FourDCTGenerator
from simcbctgenerator.organ_mask_generator import OrganMaskGenerator


def item(**fields):
    ds = Dataset()
    for key, value in fields.items():
        setattr(ds, key, value)
    return ds


def write(path, modality, study, series, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = {
        "CT": CTImageStorage,
        "RTSTRUCT": RTStructureSetStorage,
        "RTPLAN": RTPlanStorage,
    }[modality]
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(path, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.StudyInstanceUID = study
    ds.SeriesInstanceUID = series
    ds.PatientID = "synthetic"
    for k, v in fields.items():
        setattr(ds, k, v)
    ds.save_as(path)
    return ds.SOPInstanceUID


def ct(root, study, frame):
    series = generate_uid()
    for n in range(3):
        write(
            root / str(n % 2) / str(8 - n),
            "CT",
            study,
            series,
            FrameOfReferenceUID=frame,
            ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
            ImagePositionPatient=[10, 20, 30 + n * 2],
            Rows=12,
            Columns=12,
            PixelSpacing=[1, 1],
            SliceThickness=2,
            SamplesPerPixel=1,
            PhotometricInterpretation="MONOCHROME2",
            BitsAllocated=16,
            BitsStored=16,
            HighBit=15,
            PixelRepresentation=1,
            RescaleIntercept=-1000,
            RescaleSlope=1,
            PixelData=np.full((12, 12), 1000 + n, np.int16).tobytes(),
        )
    return series


def plan(root, rt, study, frame):
    return write(
        root,
        "RTPLAN",
        study,
        generate_uid(),
        FrameOfReferenceUID=frame,
        ReferencedStructureSetSequence=[item(ReferencedSOPInstanceUID=rt)],
        BeamSequence=[
            item(ControlPointSequence=[item(IsocenterPosition=[12, 23, 32])])
        ],
    )


def test_recursive_rt(tmp_path):
    study, frame = generate_uid(), generate_uid()
    series = ct(tmp_path, study, frame)
    rt = write(
        tmp_path / "nested" / "contours.bin",
        "RTSTRUCT",
        study,
        generate_uid(),
        ReferencedFrameOfReferenceSequence=[
            item(
                FrameOfReferenceUID=frame,
                RTReferencedStudySequence=[
                    item(RTReferencedSeriesSequence=[item(SeriesInstanceUID=series)])
                ],
            )
        ],
        StructureSetROISequence=[
            item(ROIName="Heart", ROINumber=1, ReferencedFrameOfReferenceUID=frame)
        ],
        ROIContourSequence=[
            item(
                ReferencedROINumber=1,
                ContourSequence=[
                    item(
                        ContourGeometricType="CLOSED_PLANAR",
                        ContourData=[12, 22, 32, 18, 22, 32, 18, 28, 32, 12, 28, 32],
                    )
                ],
            )
        ],
    )
    plan(tmp_path / "first", generate_uid(), study, frame)
    linked = plan(tmp_path / "other" / "plan", rt, study, frame)
    (tmp_path / "ignore.dcm").write_text("not dicom")
    assert len(discover_dicom(tmp_path)) == 1
    patient = Patient.from_dicom(tmp_path)
    assert patient.dicom_case.plan_uid == linked
    np.testing.assert_array_equal(patient.ct_array[:, 0, 0], [0, 1, 2])
    assert patient.ct_image.GetOrigin() == (-2, -3, -2)
    assert patient.mask_dictionary["heart"][5, 5, 1] == 1
    assert patient.mask_dictionary["heart"].IsSameImageGeometryAs(patient.ct_image)
    plan(tmp_path / "third", rt, study, frame)
    with pytest.raises(ValueError, match="Ambiguous"):
        Patient.from_dicom(tmp_path)
    assert Patient.from_dicom(tmp_path, plan_uid=linked).dicom_case.series_uid == series
    with pytest.raises(ValueError, match="No matching"):
        Patient.from_dicom(tmp_path, series_uid=generate_uid(), plan_uid=linked)
    plan(tmp_path / "wrong", rt, study, generate_uid())
    with pytest.raises(ValueError, match="FrameOfReferenceUID"):
        discover_dicom(tmp_path)


def test_ct_only(tmp_path):
    series = ct(tmp_path, generate_uid(), generate_uid())
    assert Patient.from_dicom(tmp_path).ct_image.GetOrigin() == (-5.5, -5.5, -2)
    ct(tmp_path / "different", generate_uid(), generate_uid())
    with pytest.raises(ValueError, match="Ambiguous"):
        Patient.from_dicom(tmp_path)
    assert Patient.from_dicom(tmp_path, series_uid=series).valid
    assert ReconstructionPipeline is ProjectionPipeline


def test_partial_masks(monkeypatch):
    cfg = SimpleNamespace(motion_type=SimpleNamespace(name="THORAX"), seed=5)
    gen = FourDCTGenerator(cfg, device="cpu")
    image = sitk.Image([5] * 3, sitk.sitkUInt8)
    heart = image + 1
    gen.patient = SimpleNamespace(
        ct_image=image,
        mask_dictionary={"Heart": image, "lung": image},
        motion_surrogate={"heart": heart},
        auto_segment=False,
    )
    with pytest.raises(ValueError, match="spine"):
        gen._validate_and_generate_surrogate()

    def generate(self, ct, organs):
        assert organs == ["spine"]
        return {"spine": image, "heart": image}

    monkeypatch.setattr(OrganMaskGenerator, "generate_multi_organ_masks", generate)
    gen.patient.auto_segment = True
    gen._validate_and_generate_surrogate()
    assert gen.patient.motion_surrogate["heart"] is heart


def test_supplied_masks_before_segmentation(tmp_path, monkeypatch):
    from simcbctgenerator import SegmentationPipeline
    from simcbctgenerator.cli.simulate import main

    ct(tmp_path, generate_uid(), generate_uid())
    main(["dicom", str(tmp_path)])
    heart = sitk.Image([12, 12, 3], sitk.sitkUInt8)
    heart.SetOrigin([10, 20, 30])
    heart.SetSpacing([1, 1, 2])
    heart[5, 5, 1] = 1
    patient = Patient.from_dicom(tmp_path, masks={"heart": heart}, auto_segment=False)

    def fake_cbct(self, patient, **kw):
        assert patient.mask_dictionary["heart"][5, 5, 1]
        return SimpleNamespace(cbct=patient.ct_image, fov_mask=None)

    from simcbctgenerator import Simulator
    monkeypatch.setattr(Simulator, "run", fake_cbct)
    pipe = SegmentationPipeline(organ_list=["heart"], priority=[1])
    out = pipe.run(patient=patient, output_dir=tmp_path)
    assert out["label_mask"][5, 5, 1] == 1


def test_cli_dicom_acquisition(tmp_path):
    import torch
    from simcbctgenerator import Acquisition
    from simcbctgenerator.cli.simulate import main

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    root = tmp_path / "patient"
    uid = ct(root, generate_uid(), generate_uid())
    cfg = tmp_path / "test.yaml"
    cfg.write_text("""schema_version: 2
scanner: elekta_xvi
quality: fast
geometry:
  detector_pixels_h: 64
  detector_pixels_w: 64
  angle_increments: 90
""")
    out = tmp_path / "test.npz"
    main(
        [
            "acquire",
            str(root),
            str(out),
            "--series-uid",
            uid,
            "--protocol",
            str(cfg),
            "--no-noise",
            "--no-scatter",
        ]
    )
    assert Acquisition.load(out).frames.shape == (4, 64, 64)
