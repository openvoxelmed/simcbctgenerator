"""Inspect thoracic labels with a measured phantom. Runs on CPU."""

from simcbctgenerator import PhantomConfig, PhantomPipeline, SegmentationPipeline
from case_data import folder, path, read

phantom = PhantomPipeline(PhantomConfig(phantom_path=str(path("phantom/phantom.mha"))))
pipeline = SegmentationPipeline(
    ["heart", "aorta", "lung", "spine"], simulator=phantom, use_totalsegmentator=False
)
pipeline.run(
    read("thorax/ct.mha"),
    mask_image=read("thorax/mask.mha"),
    output_dir=folder("phantom"),
)
