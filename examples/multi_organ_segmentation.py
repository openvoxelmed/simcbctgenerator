"""Use the phantom method with named masks. Runs on CPU."""

from simcbctgenerator import (
    Patient,
    PhantomConfig,
    PhantomPipeline,
    SegmentationPipeline,
)
from synthetic import case, write_case

folder = write_case()
ct, labels, _ = case()
patient = Patient.from_images(ct)
patient.mask_dictionary.update(left=labels == 1, right=labels == 2)
phantom = PhantomPipeline(
    PhantomConfig(phantom_path=str(folder / "phantom.mha")), native_grid=True
)
pipeline = SegmentationPipeline(
    ["left", "right"], priority=[3, 7], simulator=phantom, use_totalsegmentator=False
)
pipeline.run(patient=patient, output_dir="output/phantom")
