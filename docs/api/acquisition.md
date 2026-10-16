# Shared beam, scatter and noise model

Simulation and fitting share `simcbctgenerator.acquisition` for the intensity
acquisition chain. Projections are stored as **uint16 detector values**, like
real scanner frames.

## Forward model

For each view, `SharedAcquisition` computes:

```
I0 = beam_profile * mAs * photon_flux * pixel_area * photon_gain
primary = I0 * exp(-line_integrals)
scatter = SPR * percentile(primary[exp(-line_integrals) < 0.5], 5)
counts = Poisson(primary + scatter)                   # optional noise
photons_per_unit = I0 / (saturation_factor * 65535)
values = clip(round(counts / photons_per_unit), 0, 65535)
```

If the attenuated set is empty, the legacy fallback is `scatter = SPR * I0`.
The beam is the existing Gaussian with an optional floor, or the normalized
double-sigmoid profile. `BeamProfile.legacy()` preserves the simulator's inclusive
edge-to-edge detector coordinates and lateral offset; `BeamProfile.from_system_config()`
builds it from a `CBCTSystemConfig`.

This is the simulator's empirical scatter heuristic, not Monte Carlo scatter
transport. Its threshold and percentile are piecewise differentiable; crossing
selection/order boundaries is not smooth. This module does not add spatially
varying spectral bowtie hardening. Existing polychromatic projection remains
upstream and supplies effective line integrals.

## Detector values

Open beam reads `saturation_factor * 65535`, so every ray transmitting more than
`1 / saturation_factor` is pinned at the uint16 ceiling, as on a real detector.
RTK's `ProjectionsReader` converts uint16 frames with its default `I0 = 65535`:

```
line_integrals = -log(max(values, 1) / 65535)       # line_integrals_from_uint16()
```

`DRRGenerator.generate_all_projections` writes one uint16 `NNNN.mhd` per view,
which the reconstruction reads directly, and returns the same frames as a uint16
stack. No metadata files are written; everything needed to convert values back
to photons follows from the system configuration.

`from_uint16(values, photons_per_unit)` returns counts and a validity mask.
Zero is photon-starved and 65535 is censored: the true intensity is at or above
the ceiling. Censored values are kept as lower bounds, not zeroed; zeroing them
puts a step at every air/object boundary that the ramp filter rings on. For real
frames, use `photons_per_unit=1` with the flood-field I0.

## Differentiability

`DRRGenerator.add_noise_and_scatter` calls `SharedAcquisition.detector_values`
and is differentiable with respect to the line integrals and the unfrozen
beam/scatter parameters. Two switches choose which parts carry gradients; forward
values never depend on them:

- `scatter_gradient=False` treats scatter as a constant offset: no gradient flows
  through the percentile baseline or `log_spr`.
- `noise_gradient=False` freezes the Poisson noise realization, so gradients are
  those of the expected counts. This is exact for fixed-noise augmentation, but
  as an estimate of the gradient of the expected loss it is biased by about 1/λ.
- `noise_gradient=True` (default) also differentiates the √λ noise scale, which
  reduces that bias to about 1/λ².

Relative gradient bias for a squared error in the line-integral domain:

| expected photons λ | `noise_gradient=False` | `noise_gradient=True` |
|---|---|---|
| 20 | −56 % | −1.7 % |
| 150 | −3.1 % | −0.01 % |
| 3 000 | −0.14 % | 0.00 % |

Below about 10 photons neither estimate is reliable. uint16 rounding is
straight-through, and censored pixels have zero gradient. Pass a `torch.Generator`
for reproducible noise. To fit measured projections, prefer `nll()` of the measured
counts: its gradient is exact and needs no sampled noise.

```python
import torch
from simcbctgenerator.acquisition import line_integrals_from_uint16

line_integrals.requires_grad_()
values = drr.add_noise_and_scatter(
    line_integrals, generator=torch.Generator(device="cuda").manual_seed(0),
    scatter_gradient=False, noise_gradient=True,
)
loss = (line_integrals_from_uint16(values) - target).square().mean()
loss.backward()
```

Explicit intensity pre-correction is available when scatter is known or estimated:

```python
from simcbctgenerator.acquisition import corrected_line_integrals

line_integrals, valid = corrected_line_integrals(
    values, photons_per_unit=scale,
    incident_counts=incident_map, scatter_counts=estimated_scatter,
)
```

This subtracts scatter **before** dividing by I0 and taking the logarithm.
Nonpositive corrected primary and censored inputs are invalid; do not feed their
placeholders blindly into FDK.

## Fitting parameters

`nll()` evaluates Poisson or Gaussian likelihoods of counts from `from_uint16` and
accepts `scatter_gradient` as well.
Gaussian variance is `gain * mean + readout_std**2`. Choose fitted parameters
explicitly with `shared.fit_parameters(["beam.log_amplitude", "beam.log_std", "log_spr"])`;
the constructor freezes all parameters by default. Noise parameters are `log_gain`
and `log_readout`; fit them only with a Gaussian likelihood. Priors and independent
calibration are needed to distinguish fluence, scatter and attenuation; free joint
fitting alone does not establish correct image intensities.
