from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from simcbctgenerator.generate_projections import DRRGenerator
from simcbctgenerator import Simulator, Acquisition
from simcbctgenerator.utils.config import CBCTSystemConfig, Vendor


TEST_DATA_DIR = Path(__file__).parent / "test_data"


def test_varian_vendor_defaults_include_inherent_filtration():
    system_config = CBCTSystemConfig.for_vendor(Vendor.VARIAN)

    assert system_config.physics.inherent_filtration_al_mm == 2.5
    assert system_config.physics.filtration_material == "Ti"
    assert system_config.physics.filtration_mm == 0.4


def test_polychromatic_metadata_config_preserves_thresholds_and_filtration():
    system_config = Simulator.from_metadata(TEST_DATA_DIR / "metadata_varian.yaml",scanner="varian_obi",quality="balanced").config

    assert system_config.physics.polychromatic is True
    assert system_config.physics.T1 == 200.0
    assert system_config.physics.T2 == 1500.0
    assert system_config.physics.inherent_filtration_al_mm == 2.5
    assert system_config.physics.filtration_material == "Ti"
    assert system_config.physics.filtration_mm == 0.4


def test_drr_generator_passes_inherent_filtration_to_spectral_setup(tmp_path):
    system_config = CBCTSystemConfig.for_vendor(Vendor.VARIAN).with_physics(
        polychromatic=True,
        photon_flux=1.0,
        mAs=1.2,
    )

    with patch("simcbctgenerator.generate_projections.generate_spectral_data") as mock_generate:
        mock_generate.return_value = object()
        DRRGenerator(system_config=system_config)

    _, kwargs = mock_generate.call_args
    assert kwargs["inherent_filtration_al_mm"] == 2.5
    assert kwargs["filtration_material"] == "Ti"
    assert kwargs["filtration_mm"] == 0.4


def test_save_stacked_projections_preserves_open_beam_dynamic_range(tmp_path):
    system_config = CBCTSystemConfig.for_vendor(Vendor.ELEKTA)

    # The generator's uint16 detector values, including the open-beam ceiling,
    # are exported unchanged.
    values = np.array([[[65535, 39749], [24109, 8869]]], dtype=np.uint16)

    scan = Acquisition(system_config, values, np.ones((2,2)), 65535, np.empty(0), np.empty(0))
    sitk.WriteImage(scan.projection_image(), str(tmp_path / "projections_simulated.mha"))

    exported = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "projections_simulated.mha")))

    assert exported.dtype == np.uint16
    np.testing.assert_array_equal(exported, values)
