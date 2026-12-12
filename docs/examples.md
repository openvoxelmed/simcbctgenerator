# CLI examples

Run from the repository root with `ct.nii.gz`, `mask.nii.gz` and `cbct.nii.gz` in `test/test_data` or `SIMCBCT_DATA`. Outputs go to `output/inspection/cli` by default. The scan scripts accept `SIMCBCT_PROTOCOL`, and all scripts accept `SIMCBCT_OUTPUT`.

```bash
bash examples/cli/run_reconstruction.sh
bash examples/cli/run_segmentation.sh
bash examples/cli/run_regression.sh
```

The first script compares scatter correction on identical frames. The second uses supplied pelvic labels without automatic segmentation. The third aligns the planning CT to the measured CBCT with rigid registration. It assumes zero padding for this case. Pass `--impact-model` and optionally `--impact-python` to add deformable alignment.

## Real-data functional tests

Use the local inspection case under `test/test_data` or set `SIMCBCT_DATA` to a directory with the same layout. The images are excluded from Git. The original shared pelvic inputs are [CT](https://drive.google.com/file/d/1_-21jA2ayIAa1FuwW-6O1anqmF5E9_9k/view), [labels](https://drive.google.com/file/d/1TNr9E3lpNsRTkqpCd7xBnZL5ovnc9PCz/view) and [CBCT](https://drive.google.com/file/d/1AhsZ8Q93TVK4ncLlhSHpnYieMvdiTeK3/view). The thoracic case and measured phantom are separate local inputs.

Run a script from the repository root with `uv run python examples/quickstart_example.py` or run all five with the command below. Results stay in `output/inspection/` for review in 3D Slicer. Set `SIMCBCT_OUTPUT` to keep different runs separate. Repeated runs replace files of the same name. Allow about 1.5 GiB for these examples.

```bash
SIMCBCT_REAL=1 uv run pytest -q test/test_pipelines.py -k real_examples
```

| Script | Required files | What to inspect |
| --- | --- | --- |
| `quickstart_example.py` | `ct.nii.gz` | Overlay `quickstart/reference_ct.mha` and `cbct.mha` in physical coordinates. |
| `api_pipeline_example.py` | `ct.nii.gz` | Compare `reconstruction/scatter_correction_True.mha` and `scatter_correction_False.mha` with the same window. Replay `scan.npz` to change corrections. |
| `api_segmentation_example.py` | `ct.nii.gz`, `mask.nii.gz` | Overlay `segmentation/label_mask.mha` on `simulated_cbct.mha`. The pelvic protocol expects bowel 1, rectum 2 and bladder 3. |
| `api_regression_example.py` | `ct.nii.gz`, `cbct.nii.gz` | Inspect `regression/registered_ct.mha` against the measured `cbct_image.mha`. The example assumes zero padding outside the measured FOV. |
| `multi_organ_segmentation.py` | `thorax/ct.mha`, `thorax/mask.mha`, `phantom/phantom.mha` | Check `phantom/label_mask.mha` against the simulated image. Labels are heart 1, aorta 2, lung 3 and spine 4. |

The first three use CUDA and the full Elekta pelvis protocol by default. Override with `SIMCBCT_PROTOCOL` (preset or YAML). The last two run on CPU. The synthetic fixture remains available for fast automated tests. Missing real data produces an error when inspection tests are enabled.

## Compare corrections on identical frames

```bash
uv run simcbct acquire test/test_data/ct.nii.gz scan.npz --scanner varian_obi --quality balanced --seed 7
uv run simcbct reconstruct scan.npz corrected.mha
uv run simcbct reconstruct scan.npz no_scatter_correction.mha --no-scatter-correction
uv run simcbct reconstruct scan.npz uncorrected.mha --no-scatter-correction --no-beam-hardening-correction
```

The Python API keeps projections in memory. Only `save` writes an acquisition.

```python
import SimpleITK as sitk
from simcbctgenerator import Acquisition, Simulator

sim = Simulator(scanner="elekta_xvi", quality="balanced")
scan = sim.acquire(ct=sitk.ReadImage("test/test_data/ct.nii.gz"), seed=7)
corrected = sim.reconstruct(scan)
uncorrected = sim.reconstruct(
    scan, scatter_correction=False, beam_hardening_correction=False
)
scan.save("scan.npz")
replayed = Acquisition.load("scan.npz").reconstruct()
```

- Supply a scalar 3D CT in HU or a loaded patient. V2 uses the patient isocenter when available, otherwise the CT midpoint, and returns images in isocenter-relative LPS coordinates. Resample oblique inputs before use.
- Use `motion=MotionConfig(...)` and `motion_surrogate=...` for aligned masks, or pass `--motion motion.json` with a serialized MotionConfig. Automatic mask generation requires the segmentation extra. The acquisition seed controls Poisson noise. Set the motion seed separately for timing jitter.
- `scan.frames` holds uncorrected, flood-normalized uint16 detector values in view, row, column order. Archives also include the resolved system configuration, incident counts, scatter data, water correction coefficients and motion settings. Portable archives require fixed geometry. A 360-view 1024² stack alone takes 720 MiB. Allow additional memory for scatter, float projections and reconstruction.
