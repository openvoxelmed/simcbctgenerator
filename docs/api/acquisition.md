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

The formula above describes flat scatter in the fast preset. Balanced and reference use quasi-Monte Carlo (QMC) scatter maps. The balanced preset reuses a map across a block of views. This approximation can matter for moving anatomy. Polychromatic projection computes spectral attenuation upstream.

## Detector values and reconstruction

`Simulator.acquire` stores flood-normalized uint16 values in memory. In flood mode the open beam is `saturation_factor * 65535` before clipping. Raw mode clips before flat-field normalization. `scan.line_integrals()` optionally subtracts a scaled, blurred estimate of simulated scatter and applies water correction. It uses the calibrated open beam in the logarithm.

```python
raw = scan.line_integrals(scatter_correction=False, beam_hardening_correction=False)
corrected = scan.line_integrals()
```

Raw line integrals are `-log(max(frame, 1) / scan.open_beam)`. Clipping loses information. Scatter subtraction requires simulated scatter, and water correction requires polychromatic projections. RTK consumes float line integrals directly. Keep the NPZ for replay because a detector image alone lacks calibration and scatter maps.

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
