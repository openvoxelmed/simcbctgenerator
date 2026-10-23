"""Reconstructed HU are calibrated: a scatter-free water cylinder reads 0 HU."""

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from simcbctgenerator.cbct_reconstruction import SyntheticCBCTReconstruction
from simcbctgenerator.generate_projections import DRRGenerator
from simcbctgenerator.utils.config import CBCTSystemConfig, Vendor

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def water_cylinder_hu(tmp_path, **physics):
    """Median HU in the centre (r < 20 mm) and at r = 50 mm of a 200 mm water cylinder."""
    n, spacing = 160, 2.0
    axis = (np.arange(n) - (n - 1) / 2) * spacing
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    ct = sitk.GetImageFromArray(np.where((x**2 + y**2 < 100**2) & (np.abs(z) < 100), 0.0, -1000.0).astype(np.float32))
    ct.SetSpacing([spacing] * 3)
    ct.SetOrigin([-(n - 1) / 2 * spacing] * 3)
    patient = type("Patient", (), dict(ct_image=ct, ct_array=sitk.GetArrayFromImage(ct), iso_center=np.zeros(3)))
    config = (CBCTSystemConfig.for_vendor(Vendor.ELEKTA)
              .with_geometry(angle_increments=4.0, detector_pixels_h=512, detector_pixels_w=512)
              .with_reconstruction_volume(recon_size=[128, 64, 128], recon_spacing=[2.0, 2.0, 2.0],
                                          recon_origin=[-127.0, -63.0, -127.0])
              .with_physics(no_noise=True, no_scatter=True, **physics))
    DRRGenerator(output_dir=tmp_path, system_config=config).generate_all_projections(patient, save_individual=True)
    recon = sitk.GetArrayFromImage(SyntheticCBCTReconstruction(config, gpu=True).reconstruct(tmp_path)).astype(np.float32)
    c = np.array(recon.shape) // 2
    r = 2.0 * np.hypot(*np.meshgrid(np.arange(recon.shape[1]) - c[1], np.arange(recon.shape[2]) - c[2], indexing="ij"))
    slab = recon[c[0] - 5:c[0] + 5]
    return float(np.median(slab[:, r < 20])), float(np.median(slab[:, (r > 45) & (r < 55)]))


@pytest.mark.parametrize("polychromatic, tolerance", [(False, 10), (True, 40)])  # beam hardening cups ~25 HU
def test_water_reads_zero_hu_without_detector_saturation(tmp_path, polychromatic, tolerance):
    centre, mid = water_cylinder_hu(tmp_path, polychromatic=polychromatic, saturation_factor=1.0)
    assert abs(centre) < tolerance and abs(mid) < tolerance
