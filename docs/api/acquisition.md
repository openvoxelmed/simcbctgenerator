# Shared beam, scatter and noise model

Simulation and reconstruction now share `simcbctgenerator.acquisition` for the
intensity acquisition chain. The default simulator output is still normalized
log projections. The new reconstruction adapter is
`simcbct_recon.SimulatorAcquisitionLikelihood`.

## What is shared

For each view, `SharedAcquisition` computes:

```
I0 = beam_profile * mAs * photon_flux * pixel_area * photon_gain
primary = I0 * exp(-line_integrals)
scatter = SPR * percentile(primary[exp(-line_integrals) < 0.5], 5)
expected_counts = primary + scatter
```

If the attenuated set is empty, the legacy fallback is `scatter = SPR * I0`.
The beam is the existing Gaussian with an optional floor, or the normalized
double-sigmoid profile. `BeamProfile.legacy()` preserves the simulator's inclusive
edge-to-edge detector coordinates and lateral offset. Explicit `x_mm` can instead
specify physical pixel-center coordinates. Optional binning averages the native
profile, rather than evaluating it only at coarse pixel centers.

This is the simulator's empirical scatter heuristic, not Monte Carlo scatter
transport. Its threshold and percentile are piecewise differentiable; crossing
selection/order boundaries is not smooth. The implementation deliberately retains
the existing forward behavior rather than substituting a different scatter law.

The model predicts means and Poisson or Gaussian likelihoods differentiably.
Random Poisson draws are separate and not differentiated. Gaussian variance is
`gain * mean + readout_std**2`; its log-variance normalization is retained.

This module does not add spatially varying spectral bowtie hardening. Existing
polychromatic projection remains upstream and supplies effective line integrals.
The fluence profile must not be mistaken for a full spectral filter model.

## Measurement domains and inversion

Callers must choose one of:

- `raw_counts`: detector values before this pipeline's normalization, photon
  floor and clipping. Simulator values are photon counts. Real detector values
  need appropriate gain/offset calibration before a Poisson interpretation.
- `normalized_transmission`: exported transmission after calibration and clipping.
- `normalized_log`: negative logarithm of that exported transmission.

The existing simulator output chain is:

```
counts = Poisson(expected_counts)       # optional noise
transmission = max(counts, 1) / I0
transmission *= calibration * saturation_factor
transmission = clip(transmission, 1e-6, 1)
output = -log(transmission)
```

`Normalization` records the **acquisition-time** I0 map, calibration/saturation
factor and clipping bounds. `decode_counts()` uses these fixed values; changing a
model parameter during fitting must never change the decoded measurements.
Clipped endpoints, photon-floor samples and nonfinite values are masked. Their
returned zeros are placeholders, not valid observations. Metadata can be saved
and loaded as pickle-free NPZ using `save_normalization`/`load_normalization`.

The simulator has already divided its normalized projections by the beam profile.
Without scatter/noise/additional calibration, the profile cancels. Applying another
inverse beam factor directly to those log projections would double-correct them.

Explicit intensity pre-correction is available when scatter is known or estimated:

```python
from simcbctgenerator.acquisition import corrected_line_integrals

line_integrals, valid = corrected_line_integrals(
    measured, domain="raw_counts",
    incident_counts=incident_map, scatter_counts=estimated_scatter,
)
```

This subtracts scatter **before** dividing by I0 and taking the logarithm. It
preserves negative log values from noisy transmission above one. Nonpositive
corrected primary and censored inputs are invalid; do not feed their placeholders
blindly into FDK. Count-domain iterative reconstruction avoids explicit subtraction
and evaluates the likelihood of primary plus scatter instead.

## Simulator export

```python
from pathlib import Path

logs = generator.generate_all_projections(
    patient, ct_generator=motion_generator, return_projections=True,
    raw_counts_dir=Path("scan_raw_counts"),
)
```

The normal projection directory retains its log projections. The separate raw
folder receives counts from the **same noise draw**, not a second simulation.
Saved directories contain `acquisition.json` with an explicit domain,
`normalization.npz`, and `acquisition.pt` with the shared model state. The raw folder
must be outside the normal projection folder (which the legacy generator clears
when it is reinitialized). Model state can be restored using
`SharedAcquisition.from_state_dict(torch.load(path, weights_only=True))`.

For single views, `add_noise_and_scatter(..., domain="raw_counts",
return_metadata=True)` returns counts and normalization. Default behavior remains
log output. For in-memory stacks, the image records `simcbct.domain`, and the
generator exposes `last_normalization`. Returned stack spacing/origin now correctly
follow SimpleITK `(detector_x, detector_y, view)` axes.

## Reconstruction

```python
import torch
from simcbctgenerator.acquisition import SharedAcquisition, load_normalization
from simcbct_recon import (
    SimulatorAcquisitionLikelihood, prepare_measurements, reconstruct,
)

shared = SharedAcquisition.from_state_dict(
    torch.load("scan_logs/acquisition.pt", map_location="cpu", weights_only=True)
).to(initial_volume)
counts, weights = prepare_measurements(
    measured_logs, domain="normalized_log",
    normalization=load_normalization("scan_logs/normalization.npz"),
)
likelihood = SimulatorAcquisitionLikelihood(shared, likelihood="poisson")
result = reconstruct(
    motion_operator, counts, initial_volume,
    acquisition_model=likelihood, weights=weights,
)
```

For raw counts use `domain="raw_counts"` and omit normalization. Existing caller
weights may be combined with the validity mask. All-censored input is rejected.
For learning parameters, explicitly choose names with
`shared.fit_parameters(["beam.log_amplitude", "beam.log_std", "log_spr"])`, then
use `fit_acquisition()` at fixed volume before volume updates. Noise parameters
are `log_gain` and `log_readout`; fit them only with a Gaussian likelihood.
The constructor freezes parameters by default. Priors and independent calibration
are needed to distinguish fluence, scatter and attenuation; free joint fitting
alone does not establish correct image intensities.

For real A002, the input domain is extracted detector values before our logarithm.
The simulator's saturation multiplier is not applied to these measurements. A
shared Gaussian/percentile model is fitted empirically, initialized from an Elekta
profile. Matching simulator code does not establish that the preset describes
all corrections already applied by the real scanner. Averaged detector values
use a Gaussian likelihood; averaging photon counts is not itself Poisson counting.

Validation includes legacy NumPy agreement, raw/log reconstruction equivalence,
explicit inverse correction, censored-sample handling, seeded export consistency,
profile binning, checkpoint restoration, gradient checks and GPU regression.
