"""Generate a simulated regression pair. The static CT already shares the isocenter."""

from pathlib import Path
import SimpleITK as sitk
from simcbctgenerator import RegressionPipeline, Simulator
from synthetic import case, protocol

ct, _, _ = case()
folder = Path("output/regression")
folder.mkdir(exist_ok=True, parents=True)
pipeline = RegressionPipeline(simulator=Simulator(config=protocol()), use_rigid=False)
pair = pipeline.run(ct, folder, seed=7)
for key in ("cbct_image", "registered_ct", "fov_mask"):
    sitk.WriteImage(pair[key], str(folder / f"{key}.mha"))
