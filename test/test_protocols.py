import numpy as np
import pytest
import SimpleITK as sitk
import torch
from scipy.ndimage import gaussian_filter

from simcbctgenerator import CBCTSystemConfig, Simulator
from simcbctgenerator.cli.simulate import main
from simcbctgenerator.preprocessing.contrast import correct_contrast
from simcbctgenerator.utils.protocols import ALIASES


@pytest.mark.parametrize("name", [*ALIASES, "reconstruction_synthrad"])
def test_migration_matches_ini(name):
    ini = CBCTSystemConfig.preset_path(name.replace("_hn", "_HN"))
    original = Simulator(protocol=ini).config
    migrated = Simulator(protocol=name.replace("_", "-")).config
    assert migrated.model_dump(exclude={"protocol"}) == original.model_dump(
        exclude={"protocol"}
    )


def test_yaml_overrides_and_round_trip(tmp_path, capsys):
    custom = tmp_path / "custom.yml"
    custom.write_text("""schema_version: 2
scanner: varian_obi
quality: reference
physics:
  photon_flux: 4.16e5
  mas: 0.6
  scatter_correction: false
  scatter_orders: 3
geometry:
  detector_offset: -85
reconstruction:
  recon_size: [80, 60, 80]
""")
    cfg = CBCTSystemConfig.from_yaml(custom)
    assert cfg.physics.scatter_view_step == 1
    assert not cfg.physics.scatter_correction
    assert cfg.physics.photon_flux == 416000
    assert cfg.physics.mAs == 0.6 and cfg.physics.scatter_orders == 3
    assert cfg.recon_size == [80, 60, 80]
    main(["config", "--protocol", str(custom), "--mas", "1.1", "--yaml"])
    exported = tmp_path / "resolved.yaml"
    exported.write_text(capsys.readouterr().out)
    assert (
        CBCTSystemConfig.from_yaml(exported).model_dump()
        == cfg.with_physics(mAs=1.1).model_dump()
    )


def test_scanner_specific_pelvis():
    assert Simulator(protocol="pelvis").config.geometry.detector_offset == -115
    varian = Simulator(scanner="varian_obi", protocol="pelvis").config
    assert varian.geometry.detector_offset == -160
    assert varian.physics.mAs == 1.3


@pytest.mark.parametrize(
    "extra",
    [
        "physics: {mas: 1, mas: 2}",
        "physics: {mas: '1.2'}",
        "physics: {no_noise: yes}",
        "physics: {mas: .nan}",
        "physics: {mas: -1}",
        "physics: {mAs: 1}",
        "physics: {scatter_view_step: 0}",
        "physics: &hidden {kv: 110}",
        "physics: {kv: !!python/object:builtins.object {}}",
        "schema_version: 3",
        "geometry: {detector_pixel_w: 100}",
        "geometry: {angle_increments: 0}",
        "geometry: {source_detector_distance: 30}",
        "reconstruction: {recon_spacing: [1, 2]}",
        "unexpected: true",
    ],
)
def test_bad_protocol_fails_before_acquisition(tmp_path, extra):
    p = tmp_path / "bad.yaml"
    p.write_text("schema_version: 2\nscanner: elekta_xvi\n" + extra)
    with pytest.raises(ValueError):
        Simulator(protocol=p)


def test_shared_contrast_matches_slice_gaussian(monkeypatch):
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    hu = np.full((3, 21, 21), 120, dtype=np.float32)
    mask = np.zeros_like(hu, dtype=np.uint8)
    mask[1, 4:13, 6:11] = 1
    ct = sitk.GetImageFromArray(hu)
    ct.SetOrigin((5, 6, 7))
    image = correct_contrast(ct, sitk.GetImageFromArray(mask), device="cpu")
    blurred = gaussian_filter(mask.astype(np.float32), (0, 1, 1), mode="constant")
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(image), hu - blurred * hu * 0.92, atol=5e-5
    )
    assert image.IsSameImageGeometryAs(ct)


def test_validated_python_updates_and_discovery(capsys):
    main(["protocols"])
    assert "pelvis" in capsys.readouterr().out
    cfg = Simulator(protocol="pelvis").config
    old_dx = cfg.pixel_size[0]
    updated = cfg.with_geometry(detector_pixels_w=1024).with_physics(mas=0.5)
    assert updated.pixel_size[0] == old_dx / 2
    assert updated.physics.mAs == 0.5
    with pytest.raises(ValueError):
        cfg.with_physics(mass=1.5)
