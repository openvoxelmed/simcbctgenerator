# COBRA preprocessing compatibility

Before updating remote main, pin the simulator in COBRA's preprocessing/docker/requirements.txt and rebuild and test the preprocessing image.

```text
simcbctgenerator[all] @ git+https://github.com/openvoxelmed/simcbctgenerator.git@cobra
```

This revision was the remote main tip before the v2 update. It retains ProjectionPipeline.generate_projections, ProjectionPipeline.reconstruct and motion.custom_image_processing. The unpinned requirement cannot identify the exact revision in a historical image. Prefer the installed revision from that image if available.

The v2 Simulator API requires a separate COBRA migration. For XVI registration, pass the uncorrected CBCT and the online correction to RegressionPipeline.run via xvi_transform. The pipeline applies the inverse for CT resampling. Avoid applying the correction twice.
