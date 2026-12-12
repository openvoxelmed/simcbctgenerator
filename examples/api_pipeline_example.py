"""Compare scatter correction on exactly the same noisy detector frames."""

import SimpleITK as sitk
from simcbctgenerator import ReconstructionPipeline
from synthetic import case, protocol, write_case

folder = write_case()
ct, _, _ = case()
scan = ReconstructionPipeline(config=protocol()).acquire(ct, seed=7)
scan.save(folder / "scan.npz")
sitk.WriteImage(scan.projection_image(), str(folder / "detector.mha"))
for enabled in (True, False):
    cbct = scan.reconstruct(scatter_correction=enabled)
    sitk.WriteImage(cbct, str(folder / f"scatter_correction_{enabled}.mha"))
