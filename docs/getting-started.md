# Getting started

## Installation

Use Linux, Python 3.13, and uv. The published `momo-torch` package is installed automatically. Projection and the default RTK reconstruction require an NVIDIA GPU with CUDA. The phantom example runs on CPU.

```bash
uv sync --locked
uv pip install --reinstall --no-deps simpleitk-simpleelastix==2.5.0.dev49
uv run simcbct --help
uv run python examples/quickstart_example.py
```

The quickstart reads `test/test_data/ct.nii.gz` or `$SIMCBCT_DATA/ct.nii.gz` and writes the reference CT, YAML and reconstruction under `output/inspection/quickstart/`. For automatic masks install the segmentation extra with `uv sync --extra segmentation`. Use `--extra xvi` for native XVI import. Standard DICOM loading and Elekta simulation work with the base installation.

Inspect available protocols with `uv run simcbct protocols`. Run the [CLI examples](examples.md) with the local case, or [load a planning case](api/patient.md).
