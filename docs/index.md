# SimCBCTgenerator

SimCBCTGenerator uses nanodrr for projection, momo-torch for motion and RTK for FDK reconstruction. The pipelines share a scanner configuration and operate on SimpleITK images.

## V2 alpha

To reconstruct a CT with one scanner preset, run the following after installation.

```bash
uv run simcbct run ct.nii.gz cbct.mha --scanner elekta_xvi
```

Choose `elekta_xvi` (default) or `varian_obi`. Both use the existing vendor geometry, beam parameters and RTK reconstruction filters. These research presets have not been independently validated against clinical protocols.

| Quality | Primary | Scatter |
| --- | --- | --- |
| `fast` | Monochromatic | One flat estimate per view |
| `balanced` (default) | Polychromatic | 4,096 QMC paths per 8 views |
| `reference` | Polychromatic | 16,384 QMC paths every view |

Use `--no-noise` or `--no-scatter` to omit an acquisition effect. The default reconstruction applies scatter subtraction when scatter was simulated and water beam-hardening correction for polychromatic projections. Scatter subtraction uses a blurred, scaled version of the simulated scatter. It does not estimate scatter independently from measured data.


Start with [installation](getting-started.md), then choose a [pipeline](api/pipelines.md) or [compare corrections on one scan](examples.md).
