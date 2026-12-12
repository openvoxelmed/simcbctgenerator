"""Regression targets, independent organ checks and optional standalone IMPACT."""

from pathlib import Path
import numpy as np
import pytest
import SimpleITK as sitk

from simcbctgenerator import RegressionPipeline
from simcbctgenerator.registration import RegistrationConfig
from simcbctgenerator.registration.cavities import copy_air_cavities
from simcbctgenerator.registration.evaluation import organ_agreement


def pair():
    ct = np.full((16, 56, 56), -1000, np.float32)
    ct[:, 4:-4, 4:-4] = 25
    cbct = ct.copy()
    ct[4:12, 18:28, 10:20] = -900
    cbct[4:12, 18:28, 32:42] = -900
    images = [sitk.GetImageFromArray(a) for a in (ct, cbct)]
    for image in images:
        image.SetSpacing([1, 1, 2])
        image.SetOrigin([10, 20, 30])
    return images


def test_air_target_is_separate_and_protected(tmp_path):
    ct, cbct = pair()
    original = sitk.GetArrayFromImage(ct)
    pipe = RegressionPipeline(use_rigid=False)
    result = pipe.run(ct, tmp_path, cbct, air_source_hu=cbct, cbct_background=-1024)
    target = result["virtual_ct"]
    assert target[15, 23, 8] > -250 and target[37, 23, 8] < -250
    np.testing.assert_array_equal(
        original, sitk.GetArrayViewFromImage(result["registered_ct"])
    )
    assert result["ct_air"][15, 23, 8] and result["cbct_air"][37, 23, 8]
    support = sitk.GetArrayViewFromImage(result["air_weight"]) > 0
    np.testing.assert_array_equal(
        original[~support], sitk.GetArrayViewFromImage(target)[~support]
    )
    lung = cbct < -250
    fov = ct > -1024
    fov[:25, :, :] = 0
    kept = copy_air_cavities(ct, cbct, fov, lung_mask=lung)
    np.testing.assert_array_equal(
        original, sitk.GetArrayViewFromImage(kept["virtual_ct"])
    )


def test_invalid_air_source():
    ct, cbct = pair()
    with pytest.raises(ValueError, match="HU-calibrated"):
        copy_air_cavities(ct, cbct + 1024, ct > -1024)
    cbct.SetOrigin((0, 0, 0))
    with pytest.raises(ValueError, match="grid"):
        copy_air_cavities(ct, cbct, ct > -1024)


def test_organ_agreement_masks_fov_and_reports_missing():
    ct, _ = pair()
    a = sitk.Cast(ct * 0, sitk.sitkUInt8)
    b = sitk.Image(a)
    a[10, 12, 4] = 57
    b[10, 12, 6] = 57
    a[1, 2, 3] = 64
    fov = ct > -1024
    fov[:4, :, :] = 0
    scores = organ_agreement(a, b, fov)
    assert scores["urinary_bladder"]["dice"] == 0
    assert scores["urinary_bladder"]["centroid_mm"] == 4
    assert scores["femur_left"]["dice"] is None
    assert scores["femur_left"]["missing"] == ["ct", "cbct"]


def test_supplied_map_wins_and_metrics_use_unedited_ct(tmp_path, monkeypatch):
    ct, cbct = pair()
    labels = sitk.Cast(ct < -250, sitk.sitkUInt8) * 57
    calls = []

    def segment(image, executable):
        calls.append(executable)
        assert image[15, 23, 8] == -900
        return labels

    monkeypatch.setattr("simcbctgenerator.registration.evaluation.impact_seg", segment)
    result = RegressionPipeline(use_rigid=False).run(
        ct,
        tmp_path,
        cbct,
        cbct_labels=labels,
        impact_seg_executable="segment",
        air_source_hu=cbct,
        cbct_background=-1024,
    )
    assert calls == ["segment"]
    assert result["organ_metrics"]["urinary_bladder"]["dice"] == 1


def test_standalone_elastix_uses_model_and_fixed_grid(tmp_path, monkeypatch):
    from simcbctgenerator.registration import elastix

    ct, cbct = pair()
    model = tmp_path / "model with spaces.pt"
    model.touch()
    cfg = RegistrationConfig(
        model_path=model,
        elastix_parameters=Path(__file__).parents[1] / "examples/impact_mind.txt",
        libtorch_dir=tmp_path,
        elastix_bin=tmp_path,
    )
    calls = []

    def run(command, *, cwd, env, **kwargs):
        calls.append(Path(command[0]).name)
        assert str(model) in (cwd / "params.txt").read_text()
        assert env["LD_LIBRARY_PATH"].split(":")[0] == str(tmp_path)
        if calls[-1] == "transformix":
            field = sitk.Image(ct.GetSize(), sitk.sitkVectorFloat32, 3)
            field.CopyInformation(ct)
            sitk.WriteImage(field, str(cwd / "deformationField.mhd"))

    monkeypatch.setattr(elastix.subprocess, "run", run)
    result = RegressionPipeline(
        use_rigid=False, use_deformable=True, registration_config=cfg
    ).run(ct, tmp_path, cbct, cbct_background=-1024)
    assert calls == ["elastix", "transformix"]
    assert result["registered_ct"].IsSameImageGeometryAs(cbct)
    assert result["transform_path"].is_file()


def test_optional_pelvis_sct(tmp_path, monkeypatch):
    from simcbctgenerator.registration import pelvis
    from simcbctgenerator.cli.simulate import main

    ct, cbct = pair()
    calls = []

    def predict(image):
        calls.append(image.GetSize())
        return image

    monkeypatch.setattr(pelvis, "pelvis_sct", predict)
    pipe = RegressionPipeline(use_rigid=False)
    assert "virtual_ct" not in pipe.run(ct, tmp_path, cbct, cbct_background=-1024)
    with pytest.raises(ValueError, match="either"):
        pipe.run(ct, tmp_path, cbct, pelvis_sct=True, air_source_hu=cbct)
    assert not calls
    for name, image in (("ct", ct), ("cbct", cbct)):
        sitk.WriteImage(image, str(tmp_path / f"{name}.mha"))
    args = [
        "register",
        str(tmp_path / "ct.mha"),
        str(tmp_path / "cbct.mha"),
        str(tmp_path / "out"),
        "--no-rigid",
        "--cbct-background",
        "-1024",
        "--pelvis-sct",
    ]
    with pytest.raises(SystemExit):
        main(args + ["--air-source-hu", "other.mha"])
    main(args)
    assert calls == [cbct.GetSize()]
    for name in ("registered_ct", "pelvis_sct", "virtual_ct"):
        assert (tmp_path / "out" / f"{name}.mha").is_file()


def test_pelvis_tiling_preserves_grid_and_hu(monkeypatch):
    from simcbctgenerator.registration import pelvis
    import torch

    _, image = pair()
    meta = {
        "inference_config": {"patch_size": [32, 32, 32], "tile_step_size": 0.5},
        "normalization": dict.fromkeys(["input", "output"], dict(mean=-300, std=400)),
    }
    monkeypatch.setattr(pelvis, "_checkpoint", lambda: ("fake", meta))
    monkeypatch.setattr(torch.jit, "load", lambda *a, **kw: torch.nn.Identity())
    output = pelvis.pelvis_sct(image, device="cpu")
    assert output.IsSameImageGeometryAs(image)
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(output), sitk.GetArrayFromImage(image), atol=0.001
    )


def test_report_cli_runs_segmentation_and_exports_overlay(
    tmp_path, monkeypatch, capsys
):
    import json
    from simcbctgenerator.cli.simulate import main

    ct, cbct = pair()
    for name, image in (("ct", ct), ("cbct", cbct)):
        sitk.WriteImage(image, str(tmp_path / f"{name}.mha"))
    calls = []

    def segment(image, executable):
        calls.append(executable)
        return (image < -250) * 57

    monkeypatch.setattr("simcbctgenerator.registration.evaluation.impact_seg", segment)
    out = tmp_path / "report"
    main(
        [
            "register",
            str(tmp_path / "ct.mha"),
            str(tmp_path / "cbct.mha"),
            str(out),
            "--no-rigid",
            "--report",
            "--cbct-background",
            "-1024",
        ]
    )
    assert calls == ["impact-seg-konfai"] * 2
    metrics = json.loads((out / "organ_metrics.json").read_text())
    assert metrics["urinary_bladder"]["dice"] is not None
    assert metrics["small_intestine"]["dice"] is None
    assert "colon" in metrics and "rectum" not in metrics
    assert "seminal_vesicle" in capsys.readouterr().out
    html = (out / "report.html").read_text()
    assert "data:image/png;base64," in html and "N/A" in html
    assert (
        "Measured CBCT" in html and "Registered CT" in html and "Rigid CT" not in html
    )


def test_report_compares_rigid_before_deformation(tmp_path, monkeypatch):
    ct, cbct = pair()
    pipe = RegressionPipeline(use_deformable=True)

    def register(**kwargs):
        kwargs["output_dir"].mkdir()
        sitk.WriteImage(ct, str(kwargs["output_dir"] / "ct_rigid.mha"))
        return cbct, None

    monkeypatch.setattr(pipe, "register_ct_to_cbct", register)
    monkeypatch.setattr(
        "simcbctgenerator.registration.evaluation.impact_seg",
        lambda image, exe: (image < -250) * 57,
    )
    result = pipe.run(ct, tmp_path, cbct, cbct_background=-1024, report=True)
    assert result["rigid_metrics"]["urinary_bladder"]["dice"] < 1
    assert result["organ_metrics"]["urinary_bladder"]["dice"] == 1
    assert (tmp_path / "rigid_metrics.json").exists()
    html = result["report_path"].read_text()
    assert "Rigid Dice" in html
    assert (
        html.index("Measured CBCT") < html.index("Rigid CT") < html.index("Deformed CT")
    )
    assert html.count("<div hidden>") == cbct.GetDepth() - 1


@pytest.mark.parametrize("background", [None, 0])
def test_rigid_mask_uses_only_explicit_padding(tmp_path, monkeypatch, background):
    ct, cbct = pair()
    cbct[:, :4, :] = 0
    cbct[20, 20, 8] = 0
    pipe = RegressionPipeline()

    def register(**kwargs):
        mask = kwargs["fixed_mask"]
        if background is None:
            assert mask is None
        else:
            assert mask.IsSameImageGeometryAs(cbct)
            assert mask[20, 0, 8] == 0
            assert mask[20, 20, 8] == 1
        return ct, None

    monkeypatch.setattr(pipe, "register_ct_to_cbct", register)
    pipe.run(ct, tmp_path, cbct, cbct_background=background)
