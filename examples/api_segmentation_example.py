"""Map two supplied labels onto the reconstruction grid."""

from simcbctgenerator import SegmentationPipeline, Simulator
from synthetic import case, protocol

ct, labels, _ = case()
pipeline = SegmentationPipeline(
    ["left", "right"],
    simulator=Simulator(config=protocol()),
    use_totalsegmentator=False,
)
pipeline.run(ct, mask_image=labels, output_dir="output/segmentation")
