"""Inspect supplied pelvic labels on the simulated CBCT grid."""

from simcbctgenerator import SegmentationPipeline
from case_data import read, folder, simulator

pipeline = SegmentationPipeline(
    ["bowel", "rectum", "bladder"], simulator=simulator(), use_totalsegmentator=False
)
pipeline.run(
    read("ct.nii.gz"),
    mask_image=read("mask.nii.gz"),
    output_dir=folder("segmentation"),
    seed=7,
)
