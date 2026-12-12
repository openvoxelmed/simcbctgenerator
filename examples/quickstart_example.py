"""Reconstruct a small CT with the same YAML used by the CLI examples."""

import SimpleITK as sitk
from simcbctgenerator import Simulator
from synthetic import write_case

folder = write_case()
sim = Simulator(protocol=folder / "scan.yaml")
ct = sitk.ReadImage(str(folder / "ct.mha"))
sitk.WriteImage(sim.run(ct, seed=7), str(folder / "cbct.mha"))
