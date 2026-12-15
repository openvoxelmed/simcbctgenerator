# Testing V2

Run `uv run pytest -q test` from the repository root. CUDA tests skip when a GPU is unavailable. Use `uv run pytest -q test/test_pipelines.py` to check the application examples, both vendors’ metadata and geometry, CLI output grids and mask handling.

For tests of the native decoder install the `xvi` extra. CUDA projection fitting also uses `$SIMCBCT_DATA/thorax/ct.mha` when available (default root `test/test_data`). Other default tests generate small scans in pytest temporary directories. They require no downloaded patient cases, TotalSegmentator weights or Docker. Registration tests cover identity resampling and SimpleElastix rigid alignment. A controlled displacement field tests physical resampling independently of the optional ITKImpact model. The physics suite checks water HU, detector noise, scatter against a Monte Carlo reference and correction replay. These checks do not establish clinical equivalence.

## Real-data functional tests

Run `SIMCBCT_REAL=1 uv run pytest -q test/test_pipelines.py -k real_examples` to exercise all five examples and retain the results. See the [case layout and inspection checklist](../examples/README.md#real-data-functional-tests) and [native IMPACT instructions](../examples/cli/README.md#native-impact-registration).
