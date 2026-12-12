# Application pipelines

```python
import SimpleITK as sitk
from simcbctgenerator import (
    ReconstructionPipeline, RegressionPipeline, SegmentationPipeline,
    PhantomConfig, PhantomPipeline,
)

ct = sitk.ReadImage("output/demo/ct.mha")
labels = sitk.ReadImage("output/demo/labels.mha")
sim = ReconstructionPipeline(protocol="output/demo/scan.yaml")
scan = sim.acquire(ct, seed=7)
cbct = scan.reconstruct()
sitk.WriteImage(scan.projection_image(), "output/demo/detector.mha")

segment = SegmentationPipeline(["left", "right"], simulator=sim, use_totalsegmentator=False)
dataset = segment.run(ct, mask_image=labels, output_dir="output/segmentation")
pair = RegressionPipeline(simulator=sim, use_rigid=False).run(ct, "output/pair", seed=7)

phantom = PhantomPipeline(PhantomConfig(phantom_path="output/demo/phantom.mha"), native_grid=True)
texture = phantom.run(ct)
```

- **Reconstruction** uses the same class as `Simulator`. Use `run(ct)` for a single CBCT, `acquire(ct)` for replay and `return_result=True` on run or reconstruct for the image and field-of-view mask.
- **Segmentation** accepts a CT or `patient=patient`. Present label IDs take precedence over patient masks. Missing IDs fall back to patient masks, then optional automatic segmentation. The default label IDs follow organ order from 1. Set `priority=[3, 7]` for explicit IDs. Larger IDs win overlaps. Labels use nearest-neighbor resampling. With motion they describe the reference anatomy. Output includes `label_mask`, `simulated_cbct`, `resampled_ct`, `fov_mask` and CT-space `organ_masks`. A directory saves the first four when available.
- **Regression** simulates a target when `cbct_image` is omitted. For an existing pair use `RegressionPipeline().run(ct, "output/pair", cbct_image=cbct)` in a common physical frame. Rigid registration is enabled by default. Deformable registration requires Docker and `use_deformable=True`. With both off the CT is resampled to the target grid. The API returns `registered_ct`, `cbct_image`, `fov_mask` and `transform_path`. Set `crop_to_fov=False` to keep the full grid.
- **Phantom** applies a water-normalized measurement and background noise directly in image space. The measurement must contain values above the configured water threshold. The default grid is 410 × 410 × 66 at 1 × 1 × 4 mm. Use `native_grid=True` to preserve the measurement size and spacing. Pass `simulator=phantom` to segmentation for a CPU workflow. Projection physics and correction switches apply only to the projection method.

## Moving to V2

| Previous workflow | V2 |
| --- | --- |
| Separate pipeline executables | `simcbct run`, `acquire`, `reconstruct`, `segment`, `register`, `phantom` |
| Router and standard simulator | `Simulator` or its aliases `ReconstructionPipeline` and `ProjectionPipeline` |
| Per-view MHD folder | `scan.save("scan.npz")` for replay or `scan.projection_image()` for detector export |
| Application INI | Scanner YAML and explicit pipeline options |
| Motion imports under simcbctgenerator | Import model code from `momo` |

For measured exposure and panel dimensions use `Simulator.from_metadata("metadata.yaml", scanner="varian_obi", geometry_xml="geometry.xml")`. XML supplies per-view geometry. Keep those files for reproducibility. Use `contrast_mask=` on acquisition to request contrast suppression.
