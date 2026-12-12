"""Inspect correction effects with one real CT and identical noisy frames."""

import SimpleITK as sitk
from case_data import read, folder, simulator

out = folder("reconstruction")
scan = simulator().acquire(read("ct.nii.gz"), seed=7)
scan.save(out / "scan.npz")
sitk.WriteImage(scan.projection_image(), str(out / "detector.mha"))
for enabled in (True, False):
    cbct = scan.reconstruct(scatter_correction=enabled)
    sitk.WriteImage(cbct, str(out / f"scatter_correction_{enabled}.mha"))
