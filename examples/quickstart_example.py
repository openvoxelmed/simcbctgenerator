"""Inspect a pelvic CT reconstruction alongside its isocenter-relative reference."""

import SimpleITK as sitk
from simcbctgenerator import Patient
from case_data import read, folder, simulator

out = folder("quickstart")
patient = Patient.from_images(read("ct.nii.gz"))
sim = simulator()
(out / "scan.yaml").write_text(sim.config.to_yaml())
sitk.WriteImage(patient.ct_image, str(out / "reference_ct.mha"))
sitk.WriteImage(sim.run(patient, seed=7), str(out / "cbct.mha"))
