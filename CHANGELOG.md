# Changelog

All notable changes to `simcbctgenerator` are documented in this file.

## [2.0.0a1]

First V2 alpha prerelease prepared for PyPI distribution.

### Added
- Unified `simcbct` CLI (`run`, `acquire`, `reconstruct`, `segment`, `register`, `phantom`, `dicom`, `protocols`, `config`).
- `Simulator` and `Acquisition` replay API with portable `.npz` frame archives and reusable `<output>.simulation.yaml` provenance files.
- YAML scanner presets (`elekta_xvi`, `varian_obi`), anatomical protocols, and quality levels (`fast`, `balanced`, `reference`), while retaining legacy `.ini` preset import.
- Polychromatic projection, quasi-Monte Carlo (`qmc`) scatter simulation, and scatter/water pre-corrections built on `nanodrr`.
- Recursive planning DICOM discovery and loading (`discover_dicom`, `Patient.from_dicom`) without requiring an XVI installation.
- High-level pipelines: `ReconstructionPipeline`, `ProjectionPipeline`, `SegmentationPipeline`, `RegressionPipeline` (SimpleElastix rigid alignment, optional ITKImpact / standalone Elastix deformable registration, COBRA air-cavity blending, optional `pelvis` sCT extra and HTML review reports), `PhantomPipeline`, and `ProjectionFittingPipeline`.
- PyPI packaging metadata with SPDX `Apache-2.0` license expression, narrow sdist include rules excluding patient/calibration/private data, and GitHub Actions CI + Trusted Publishing release workflow.

### Changed
- Motion modeling is now provided by the standalone `momo-torch` dependency (`momo-torch>=0.1.0,<0.2`) instead of a sibling checkout.
- Removed direct git URL references from distribution metadata to comply with PyPI requirements; the `xvi` extra installs PyPI XDRT 0.2.2.dev0. The simulator reads the XVI correction matrix and can prealign CT via `simcbct register --xvi`.
