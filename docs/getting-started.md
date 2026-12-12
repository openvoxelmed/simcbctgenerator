# Getting started

## Installation

Use Linux, Python 3.13, uv and a sibling checkout of `momo-torch` at `../momo-torch`. Projection and the default RTK reconstruction require an NVIDIA GPU with CUDA. The phantom example runs on CPU.

```bash
uv sync --locked
uv run simcbct --help
uv run python examples/quickstart_example.py
```

The example writes a synthetic CT, labels, phantom, YAML and reconstruction under `output/demo/`. For automatic masks install the segmentation extra with `uv sync --extra segmentation`. Use `--extra xvi` for native XVI import. Standard DICOM loading and Elekta simulation work with the base installation.

Inspect available protocols with `uv run simcbct protocols`. Run the [CLI examples](examples.md) with the generated files, or [load a planning case](api/patient.md).
