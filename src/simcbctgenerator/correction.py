"""Projection pre-corrections that a CBCT system applies before reconstruction.

The simulated detector frames carry scatter and, with polychromatic projection, beam
hardening. A clinical system (e.g. Elekta XVI) removes both from the raw frames before FDK:
it subtracts a kernel-based scatter estimate from the counts and maps the log-attenuation
of each pixel to that of water at one energy. Both are reproduced here on the uint16
detector values, so the corrected frames are read by RTK exactly as uncorrected ones.

The scatter estimate is the simulator's true scatter, heavily low-pass filtered and scaled
by a fraction below one, so it leaves a realistic smooth residual instead of an exact
subtraction. The water correction is a polynomial per detector column from the polychromatic
line integral of water to its line integral at the spectrum's reference energy, the energy
whose attenuation (``mu_ref_water``) calibrates the reconstruction to HU.
"""

import numpy as np
import torch

from simcbctgenerator.acquisition import UINT16_CEILING

WATER_CORRECTION_DEGREE = 5


def gaussian_lowpass(image, sigma_px):
    """Separable Gaussian blur of an (H, W) tensor, edges replicated."""
    if sigma_px <= 0:
        return image
    radius = int(np.ceil(3 * sigma_px))
    x = torch.arange(-radius, radius + 1, dtype=image.dtype, device=image.device)
    kernel = torch.exp(-x.square() / (2 * sigma_px**2))
    kernel = (kernel / kernel.sum())[None, None]
    out = image[None, None]
    for dim in (2, 3):
        pad = (radius, radius, 0, 0) if dim == 3 else (0, 0, radius, radius)
        weights = kernel[..., None, :] if dim == 3 else kernel[..., :, None]
        out = torch.nn.functional.conv2d(torch.nn.functional.pad(out, pad, mode="replicate"), weights)
    return out[0, 0]


def scatter_estimate(scatter, *, fraction, sigma_px):
    """The scatter a kernel-based correction would estimate: ``fraction`` x the low-passed true scatter."""
    return fraction * gaussian_lowpass(scatter, sigma_px)


def subtract_scatter(values, scatter_values, *, floor):
    """Scatter-corrected uint16-valued frame: values minus scatter, at least ``floor`` x values.

    ``scatter_values`` is the scatter estimate in the same detector units (counts divided by
    photons per unit). Censored pixels (65535) carry no measurement and are kept as they are,
    the floor keeps the corrected signal positive where the estimate exceeds the measurement.
    This is the counts side of ``acquisition.corrected_line_integrals``, written back as a frame.
    """
    scatter_values = torch.broadcast_to(scatter_values.to(values), values.shape)
    corrected = torch.maximum(values - scatter_values, floor * values).round()
    return torch.where(values >= UINT16_CEILING, values, corrected.clamp(0, UINT16_CEILING))


def water_line_integrals(weights, ratio_water, line_integrals):
    """Polychromatic line integrals ``(..., n)`` of water whose reference-energy line integrals are ``line_integrals``.

    ``weights`` (bins, ...) are normalised detected spectra, ``ratio_water`` (bins,) is
    mu_water(E) / mu_water(E0), as the projector uses them.
    """
    weights = np.asarray(weights, dtype=np.float64)
    ratio = np.asarray(ratio_water, dtype=np.float64).reshape((-1,) + (1,) * weights.ndim)
    transmission = (weights[..., None] * np.exp(-ratio * np.asarray(line_integrals, dtype=np.float64))).sum(0)
    return -np.log(transmission)


def water_correction_coefficients(weights, ratio_water, *, max_line_integral, degree=WATER_CORRECTION_DEGREE,
                                  samples=256):
    """Polynomials (degree + 1, columns), np.polyval order, from polychromatic to reference-energy water line integrals.

    ``weights`` (bins,) or (bins, columns) are the detected spectra, one per detector column
    for a beam that varies across the panel. The fit covers polychromatic line integrals from
    0 to ``max_line_integral`` (the largest the uint16 frames can hold), so measured values
    stay inside it.
    """
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights[:, None] if weights.ndim == 1 else weights
    reference = np.linspace(0.0, 1.0, samples)
    # Extend the water range until even the hardest column's polychromatic integral passes the maximum.
    top = max_line_integral
    while water_line_integrals(weights, ratio_water, top).min() < max_line_integral:
        top *= 1.25
    reference = reference * top
    poly = water_line_integrals(weights, ratio_water, reference)  # (columns, samples)
    coefficients = np.empty((degree + 1, weights.shape[1]))
    for column, measured in enumerate(poly):
        inside = measured <= max_line_integral * 1.05
        coefficients[:, column] = np.polyfit(measured[inside], reference[inside], degree)
    return coefficients


def correct_water(values, open_beam, coefficients):
    """Water beam-hardening corrected uint16-valued frame (H, W).

    The frame's line integrals -log(values / open_beam) are mapped by the per-column
    polynomials ``coefficients`` (degree + 1, W) tensor and written back with the same open
    beam. Censored pixels (65535) are kept.
    """
    measured = -torch.log(values.clamp_min(1) / open_beam)
    corrected = torch.zeros_like(measured)
    for c in coefficients.to(measured):
        corrected = corrected * measured + c
    out = (open_beam * torch.exp(-corrected)).round().clamp(0, UINT16_CEILING)
    return torch.where(values >= UINT16_CEILING, values, out)
