# Testing V2

Run `uv run pytest -q test` from the repository root. CUDA tests skip when a GPU is unavailable. Use `uv run pytest -q test/test_pipelines.py` to check the application examples, both vendors’ metadata and geometry, CLI output grids and mask handling.

Tests generate small scans in pytest temporary directories. They require no downloaded patient cases, TotalSegmentator weights or Docker. Registration tests cover identity resampling and SimpleElastix rigid alignment. Docker deformation is outside this suite. The physics suite checks water HU, detector noise, scatter against a Monte Carlo reference and correction replay. These checks do not establish clinical equivalence.
