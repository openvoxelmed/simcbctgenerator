"""Register the planning CT to the measured CBCT and inspect full-grid outputs."""

import SimpleITK as sitk
from simcbctgenerator import RegressionPipeline
from case_data import read, folder

out = folder("regression")
pair = RegressionPipeline().run(
    read("ct.nii.gz"),
    out,
    cbct_image=read("cbct.nii.gz"),
    crop_to_fov=False,
    cbct_background=0,
)
for key in ("cbct_image", "registered_ct", "fov_mask"):
    sitk.WriteImage(pair[key], str(out / f"{key}.mha"))
