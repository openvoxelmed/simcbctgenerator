"""End-to-end V2 workflows on synthetic data."""

from pathlib import Path
import runpy
import numpy as np
import pytest
import SimpleITK as sitk
import torch

from simcbctgenerator import SegmentationPipeline, Simulator
from simcbctgenerator.cli.simulate import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from synthetic import write_case

    return write_case()


def read(path):
    return sitk.ReadImage(str(path))


def test_phantom_and_registration(demo):
    runpy.run_path(str(EXAMPLES / "multi_organ_segmentation.py"))
    labels = read("output/phantom/label_mask.mha")
    assert set(np.unique(sitk.GetArrayFromImage(labels))) == {0, 3, 7}
    main(
        [
            "phantom",
            str(demo / "ct.mha"),
            str(demo / "phantom.mha"),
            "texture.mha",
            "--native-grid",
        ]
    )
    main(["register", str(demo / "ct.mha"), "texture.mha", "pair", "--no-rigid"])
    target = read("pair/cbct_image.mha")
    assert target.IsSameImageGeometryAs(read("pair/registered_ct.mha"))
    assert target.IsSameImageGeometryAs(read("pair/fov_mask.mha"))
    assert np.any(sitk.GetArrayFromImage(read("pair/fov_mask.mha")))


def test_require_supplied_masks(demo):
    pipeline = SegmentationPipeline(["heart"], use_totalsegmentator=False)
    ct = read(demo / "ct.mha")
    with pytest.raises(ValueError, match="heart"):
        pipeline.run(ct)
    mask = read(demo / "labels.mha")
    mask.SetOrigin([10, 10, 10])
    with pytest.raises(ValueError, match="grid"):
        pipeline.run(ct, mask_image=mask)


@pytest.mark.parametrize("vendor", ["elekta", "varian"])
def test_scanner_metadata_with_xml(vendor):
    root = Path(__file__).parent / "test_data"
    sim = Simulator.from_metadata(
        root / f"metadata_{vendor}.yaml",
        geometry_xml=root / f"geometry_{vendor}.xml",
        scanner={"elekta": "elekta_xvi", "varian": "varian_obi"}[vendor],
    )
    assert sim.config.has_xml_geometry and len(sim.config.effective_angles) > 1


@cuda
def test_cli_segmentation(demo):
    main(
        [
            "segment",
            str(demo / "ct.mha"),
            "seg",
            "--labels",
            str(demo / "labels.mha"),
            "--organs",
            "left",
            "right",
            "--protocol",
            str(demo / "scan.yaml"),
            "--no-auto-segment",
        ]
    )
    image = read("seg/simulated_cbct.mha")
    for key in ["resampled_ct", "fov_mask", "label_mask"]:
        assert image.IsSameImageGeometryAs(read(f"seg/{key}.mha"))
    assert set(np.unique(sitk.GetArrayFromImage(read("seg/label_mask.mha")))) == {
        0,
        1,
        2,
    }


@cuda
@pytest.mark.parametrize(
    ("script", "output"),
    [
        ("quickstart", "demo/cbct"),
        ("api_pipeline", "demo/scatter_correction_False"),
        ("api_segmentation", "segmentation/label_mask"),
        ("api_regression", "regression/registered_ct"),
    ],
)
def test_examples(demo, script, output):
    runpy.run_path(str(EXAMPLES / f"{script}_example.py"))
    image = read(f"output/{output}.mha")
    assert np.ptp(sitk.GetArrayFromImage(image).astype(float)) > 0
    assert not list(Path.cwd().rglob("*.mhd"))


def test_only_missing_organs_reach_auto_segmentation(demo, monkeypatch):
    from simcbctgenerator import Patient, PhantomConfig, PhantomPipeline
    from simcbctgenerator.organ_mask_generator import OrganMaskGenerator

    ct = read(demo / "ct.mha")
    labels = read(demo / "labels.mha")
    patient = Patient.from_images(ct)
    patient.mask_dictionary["heart"] = labels == 1

    def generate(self, image, organs):
        assert organs == ["lung"]
        return {"lung": labels == 2}

    monkeypatch.setattr(OrganMaskGenerator, "generate_multi_organ_masks", generate)
    backend = PhantomPipeline(
        PhantomConfig(phantom_path=str(demo / "phantom.mha")), native_grid=True
    )
    pipe = SegmentationPipeline(["heart", "lung"], simulator=backend)
    result = pipe.run(patient=patient)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(result["label_mask"]), sitk.GetArrayFromImage(labels)
    )
    assert set(patient.mask_dictionary) == {"heart"}
    with pytest.raises(ValueError, match="lung"):
        pipe.run(patient=patient, auto_segment=False)


def test_cli_preserves_input_files(demo):
    with pytest.raises(SystemExit) as exc:
        main(["register", "ct.mha", "pair/cbct_image.mha", "pair"])
    assert exc.value.code == 2


def test_rigid_registration_keeps_working_directory_clean(demo):
    from simcbctgenerator import RegressionPipeline

    ct = read(demo / "ct.mha")
    pair = RegressionPipeline().run(ct, "pair", cbct_image=ct, crop_to_fov=False)
    assert pair["registered_ct"].IsSameImageGeometryAs(ct)
    assert Path("pair/registration/RigidTransformParameters.0.txt").is_file()
    assert not Path("TransformParameters.0.txt").exists()
    assert not Path("result.0.nii").exists()
