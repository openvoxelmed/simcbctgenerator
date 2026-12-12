"""End-to-end V2 workflows on synthetic data."""

from pathlib import Path
import runpy
import os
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
    from simcbctgenerator import PhantomConfig, PhantomPipeline

    backend = PhantomPipeline(
        PhantomConfig(phantom_path=str(demo / "phantom.mha")), native_grid=True
    )
    mask = read(demo / "labels.mha")
    mask = sitk.ChangeLabel(mask, {1: 3, 2: 7})
    pipeline = SegmentationPipeline(
        ["left", "right"],
        priority=[3, 7],
        simulator=backend,
        use_totalsegmentator=False,
    )
    labels = pipeline.run(read(demo / "ct.mha"), mask_image=mask)["label_mask"]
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
def test_simulated_regression_pair(demo):
    from simcbctgenerator import RegressionPipeline

    sim = Simulator(protocol=demo / "scan.yaml")
    pair = RegressionPipeline(simulator=sim, use_rigid=False).run(
        read(demo / "ct.mha"), "pair", seed=7
    )
    assert pair["registered_ct"].IsSameImageGeometryAs(pair["cbct_image"])
    assert not list(Path.cwd().rglob("*.mhd"))


@pytest.mark.skipif(
    os.getenv("SIMCBCT_REAL") != "1",
    reason="Set SIMCBCT_REAL=1 for persistent patient inspection outputs",
)
@pytest.mark.parametrize(
    ("script", "output"),
    [
        ("quickstart_example", "quickstart/cbct"),
        ("api_pipeline_example", "reconstruction/scatter_correction_False"),
        ("api_segmentation_example", "segmentation/label_mask"),
        ("api_regression_example", "regression/registered_ct"),
        ("multi_organ_segmentation", "phantom/label_mask"),
    ],
)
def test_real_examples(script, output, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from case_data import OUTPUT

    runpy.run_path(str(EXAMPLES / f"{script}.py"))
    image = read(OUTPUT / f"{output}.mha")
    array = sitk.GetArrayFromImage(image)
    assert np.isfinite(array).all() and np.ptp(array.astype(float)) > 0
    if output.endswith("label_mask"):
        assert image.IsSameImageGeometryAs(
            read(OUTPUT / Path(output).parent / "simulated_cbct.mha")
        )
        assert set(np.unique(array)) == set(range(5 if "phantom" in output else 4))
    if "reconstruction" in output:
        corrected = read(OUTPUT / "reconstruction/scatter_correction_True.mha")
        assert image.IsSameImageGeometryAs(corrected)
        assert np.any(array != sitk.GetArrayViewFromImage(corrected))
    if "regression" in output:
        assert image.IsSameImageGeometryAs(read(OUTPUT / "regression/cbct_image.mha"))
        assert set(
            np.unique(sitk.GetArrayFromImage(read(OUTPUT / "regression/fov_mask.mha")))
        ) == {0, 1}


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


def test_native_impact_applies_physical_field(demo, monkeypatch):
    from simcbctgenerator import RegressionPipeline
    from simcbctgenerator.registration import (
        RegistrationConfig,
        RegistrationError,
        impact,
    )

    ct = read(demo / "ct.mha")
    pipe = RegressionPipeline(use_rigid=False, use_deformable=True)
    with pytest.raises(RegistrationError, match="TorchScript"):
        pipe.run(ct, "pair", ct)
    model = demo / "test.pt"
    model.touch()
    pipe.registration_config = RegistrationConfig(model_path=model, spacing_mm=4)

    def displacement(
        fixed, moving, model_path, field_path, device, spacing, regularization
    ):
        assert model_path == model
        grid = read(fixed)
        field = np.zeros((*grid.GetSize()[::-1], 3), dtype=np.float32)
        field[..., 0] = 4
        image = sitk.GetImageFromArray(field, isVector=True)
        image.CopyInformation(grid)
        sitk.WriteImage(image, str(field_path))

    monkeypatch.setattr(impact, "register", displacement)
    import itk

    monkeypatch.setattr(itk, "ImpactCoarseRegistration", object(), raising=False)
    result = pipe.run(ct, "pair", ct, crop_to_fov=False)
    assert read(result["transform_path"]).IsSameImageGeometryAs(ct)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(result["registered_ct"])[:, :, :-1],
        sitk.GetArrayFromImage(ct)[:, :, 1:],
    )
