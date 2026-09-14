"""Shared differentiable intensity acquisition, with explicit measurement domains.

Matches the simulator's empirical fluence and percentile-scatter model. This
is not a spatially varying spectral bowtie model. Spectral projection, when
used, supplies the effective line integral upstream of this module.
"""

from dataclasses import dataclass
from enum import Enum
import math

import torch
from torch import nn


class ProjectionDomain(str, Enum):
    RAW_COUNTS = "raw_counts"
    NORMALIZED_TRANSMISSION = "normalized_transmission"
    NORMALIZED_LOG = "normalized_log"


def _tensor(value):
    value = (
        torch.as_tensor(value, dtype=torch.float64)
        if isinstance(value, (float, int))
        else torch.as_tensor(value)
    )
    return value if value.is_floating_point() else value.to(torch.float64)


def _positive(value, name):
    value = _tensor(value)
    if not torch.isfinite(value).all() or (value <= 0).any():
        raise ValueError(f"{name} must be positive finite")
    return value


@dataclass(frozen=True)
class Normalization:
    """Acquisition-time constants; never replace these with fitted fluence.

    Arrays may be scalars, detector maps or stacks broadcastable to measurements.
    Both the photon floor and transmission clipping censor the exported data.
    """

    incident_counts: torch.Tensor
    factor: torch.Tensor
    count_floor: float = 1.0
    transmission_min: float = 1e-6
    transmission_max: float = 1.0

    def __post_init__(self):
        for key in ("incident_counts", "factor"):
            object.__setattr__(
                self, key, _positive(getattr(self, key), key).detach().clone()
            )
        if not (
            math.isfinite(self.count_floor)
            and self.count_floor >= 0
            and 0 < self.transmission_min < self.transmission_max
            and math.isfinite(self.transmission_max)
        ):
            raise ValueError("invalid floor/clipping bounds")

    def state_dict(self):
        return {
            k: v.detach().cpu() if torch.is_tensor(v) else v
            for k, v in vars(self).items()
        }


def encode_counts(counts, *, domain, normalization=None):
    """Export counts. Raw output is before photon floor, normalization or clipping."""
    domain = ProjectionDomain(domain)
    counts = _tensor(counts)
    if domain == ProjectionDomain.RAW_COUNTS:
        return counts
    if normalization is None:
        raise ValueError("normalized output requires acquisition-time normalization")
    n = normalization
    transmission = (
        counts.clamp_min(n.count_floor)
        / n.incident_counts.to(counts)
        * n.factor.to(counts)
    ).clamp(n.transmission_min, n.transmission_max)
    return (
        -transmission.log()
        if domain == ProjectionDomain.NORMALIZED_LOG
        else transmission
    )


def decode_counts(values, *, domain, normalization=None):
    """Return (detector counts, valid mask). Censored pixels get zero placeholders.

    Decoding is a preprocessing operation with fixed acquisition-time metadata.
    Poisson/Gaussian likelihoods subsequently consume counts. There is no second
    inverse beam-profile correction on normalized projections.
    """
    domain = ProjectionDomain(domain)
    values = _tensor(values).detach()
    if domain == ProjectionDomain.RAW_COUNTS:
        valid = torch.isfinite(values)
        return torch.where(valid, values, 0), valid
    if normalization is None:
        raise ValueError("decoding normalized data requires its original normalization")
    n = normalization
    t = (-values).exp() if domain == ProjectionDomain.NORMALIZED_LOG else values
    counts = t * n.incident_counts.to(t) / n.factor.to(t)
    # Allow roundoff at exported boundaries; do not treat clipped endpoints as data.
    eps = 8 * torch.finfo(t.dtype).eps
    valid = (
        torch.isfinite(values)
        & torch.isfinite(counts)
        & (t > n.transmission_min * (1 + eps))
        & (t < n.transmission_max * (1 - eps))
        & (counts > n.count_floor * (1 + eps))
    )
    return torch.where(valid, counts, 0), valid


class BeamProfile(nn.Module):
    """The simulator's Gaussian/floor or normalized double-sigmoid profile.

    x_mm is explicit to avoid guessing detector offsets or pixel conventions.
    legacy() preserves the simulator's inclusive linspace at detector edges.
    """

    def __init__(
        self,
        x_mm,
        rows,
        *,
        amplitude=1.0,
        std=522.0,
        floor=0.0,
        kind="gaussian",
        ds_Afloor=0.0,
        ds_edge1=0.0,
        ds_slope1=0.0,
        ds_edge2=0.0,
        ds_slope2=0.0,
        binning=1,
    ):
        super().__init__()
        x = _tensor(x_mm)
        if x.ndim != 1 or not x.numel() or not torch.isfinite(x).all() or rows < 1:
            raise ValueError("x_mm must be a finite vector and rows positive")
        if (
            kind not in ("gaussian", "double_sigmoid")
            or floor < 0
            or not 0 <= ds_Afloor <= 1
        ):
            raise ValueError("invalid beam profile configuration")
        self.register_buffer("x_mm", x.detach().clone())
        if (
            not isinstance(binning, int)
            or binning < 1
            or int(rows) % binning
            or x.numel() % binning
        ):
            raise ValueError("profile dimensions must be divisible by integer binning")
        self.rows, self.kind, self.binning = int(rows), kind, binning
        for name, value in dict(
            log_amplitude=math.log(float(_positive(amplitude, "amplitude"))),
            log_std=math.log(float(_positive(std, "std"))),
            floor=floor,
            ds_Afloor=ds_Afloor,
            ds_edge1=ds_edge1,
            ds_slope1=ds_slope1,
            ds_edge2=ds_edge2,
            ds_slope2=ds_slope2,
        ).items():
            if not math.isfinite(value):
                raise ValueError("beam parameters must be finite")
            self.register_parameter(
                name, nn.Parameter(x.new_tensor(value), requires_grad=False)
            )

    @classmethod
    def legacy(cls, *, rows, columns, pixel_size_mm, offset_mm, **parameters):
        if (
            columns < 1
            or pixel_size_mm <= 0
            or not math.isfinite(pixel_size_mm + offset_mm)
        ):
            raise ValueError("invalid detector dimensions")
        x = (
            torch.linspace(
                -columns * pixel_size_mm / 2,
                columns * pixel_size_mm / 2,
                columns,
                dtype=torch.float64,
            )
            + offset_mm
        )
        return cls(x, rows, **parameters)

    def forward(self):
        if self.kind == "gaussian":
            profile = torch.maximum(
                self.log_amplitude.exp()
                * torch.exp(-self.x_mm.square() / (2 * self.log_std.exp().square())),
                self.floor.clamp_min(0),
            )
        else:
            rise = torch.sigmoid((self.x_mm - self.ds_edge1) * self.ds_slope1)
            second = 1 - torch.sigmoid((self.x_mm - self.ds_edge2) * self.ds_slope2)
            profile = rise * second + self.ds_Afloor.clamp(0, 1) * (1 - rise)
            profile = (
                self.log_amplitude.exp()
                * profile
                / profile.max().clamp_min(torch.finfo(profile.dtype).tiny)
            )
        profile = profile.reshape(-1, self.binning).mean(-1)
        return profile[None].expand(self.rows // self.binning, -1)

    def get_extra_state(self):
        return dict(rows=self.rows, kind=self.kind, binning=self.binning)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError(
                "construct BeamProfile with the saved profile kind and shape"
            )


class SharedAcquisition(nn.Module):
    """Mean = I0*exp(-p) + SPR*low-percentile attenuated primary.

    Percentile selection is per view, with the exact legacy fallback to I0 when
    no transmission is below 0.5. The threshold and quantile are only piecewise
    differentiable; this preserves the existing simulator, not a smooth surrogate.
    Random sampling is separate from differentiable means and likelihoods.
    """

    def __init__(
        self,
        beam,
        fluence,
        *,
        spr=1.6,
        scatter_enabled=True,
        noise_gain=1.0,
        readout_std=1.0,
    ):
        super().__init__()
        self.beam = beam
        if spr < 0 or not math.isfinite(spr):
            raise ValueError("spr must be finite nonnegative")
        self.scatter_enabled = bool(scatter_enabled and spr > 0)
        for name, value in dict(
            log_fluence=float(_positive(fluence, "fluence")),
            log_spr=max(spr, 1e-12),
            log_gain=float(_positive(noise_gain, "noise_gain")),
            log_readout=float(_positive(readout_std, "readout_std")),
        ).items():
            self.register_parameter(
                name,
                nn.Parameter(
                    beam.x_mm.new_tensor(math.log(value)), requires_grad=False
                ),
            )

    def incident(self):
        return (self.log_fluence.exp() * self.beam()).clamp_min(1e-6)

    def components(self, line_integrals):
        if line_integrals.ndim != 2 or tuple(line_integrals.shape) != tuple(
            self.incident().shape
        ):
            raise ValueError("line_integrals must match the (rows,columns) detector")
        incident = self.incident().to(line_integrals)
        transmission = torch.exp(-line_integrals)
        primary = incident * transmission
        if self.scatter_enabled:
            attenuated = primary[transmission < 0.5]
            baseline = (
                torch.quantile(attenuated, 0.05) if attenuated.numel() else incident
            )
            scatter = self.log_spr.exp() * baseline
        else:
            scatter = torch.zeros_like(incident)
        return incident, primary, torch.broadcast_to(scatter, primary.shape)

    def mean_counts(self, line_integrals):
        _, primary, scatter = self.components(line_integrals)
        return primary + scatter

    def normalization(self, *, calibration=1.0, saturation_factor=1.0):
        factor = _positive(calibration, "calibration") * _positive(
            saturation_factor, "saturation_factor"
        )
        return Normalization(self.incident(), factor)

    def predict(self, line_integrals, *, domain, normalization=None):
        return encode_counts(
            self.mean_counts(line_integrals), domain=domain, normalization=normalization
        )

    @torch.no_grad()
    def sample_poisson(self, line_integrals, *, generator=None):
        return torch.poisson(self.mean_counts(line_integrals), generator=generator)

    def nll(self, line_integrals, counts, *, likelihood="poisson"):
        mean = self.mean_counts(line_integrals).clamp_min(
            torch.finfo(line_integrals.dtype).tiny
        )
        if likelihood == "poisson":
            return (
                mean
                - counts
                + counts
                * (counts.clamp_min(torch.finfo(counts.dtype).tiny).log() - mean.log())
            )
        if likelihood != "gaussian":
            raise ValueError("likelihood must be poisson or gaussian")
        variance = self.log_gain.exp() * mean + self.log_readout.exp().square()
        return 0.5 * ((counts - mean).square() / variance + variance.log())

    def fit_parameters(self, names):
        names = tuple(names)
        parameters = dict(self.named_parameters())
        if set(names) - parameters.keys():
            raise ValueError(
                f"unknown acquisition parameters: {set(names) - parameters.keys()}"
            )
        for name, parameter in parameters.items():
            parameter.requires_grad_(name in names)
        return [parameters[name] for name in names]

    def get_extra_state(self):
        return dict(scatter_enabled=self.scatter_enabled, model="legacy_percentile_v1")

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError(
                "construct SharedAcquisition with the saved scatter configuration"
            )

    @classmethod
    def from_state_dict(cls, state):
        settings = state["beam._extra_state"]
        beam = BeamProfile(state["beam.x_mm"], **settings)
        enabled = state["_extra_state"]["scatter_enabled"]
        model = cls(beam, 1.0, spr=1.0 if enabled else 0.0, scatter_enabled=enabled)
        model.load_state_dict(state)
        return model

    @classmethod
    def from_system_config(cls, config, *, photon_flux):
        p, g = config.physics, config.geometry
        beam = BeamProfile.legacy(
            rows=g.detector_pixels_h,
            columns=g.detector_pixels_w,
            pixel_size_mm=config.pixel_size[0],
            offset_mm=g.detector_offset,
            amplitude=config.bp_amplitude,
            std=config.bp_std,
            floor=config.bp_floor,
            kind="double_sigmoid" if config.bp_ds_slope1 != 0 else "gaussian",
            ds_Afloor=config.bp_ds_Afloor,
            ds_edge1=config.bp_ds_edge1,
            ds_slope1=config.bp_ds_slope1,
            ds_edge2=config.bp_ds_edge2,
            ds_slope2=config.bp_ds_slope2,
        )
        fluence = (
            p.mAs
            * photon_flux
            * config.pixel_size[0]
            * config.pixel_size[1]
            * p.photon_gain
        )
        return cls(beam, fluence, spr=p.spr, scatter_enabled=not p.no_scatter)


def save_normalization(path, normalization):
    """Portable, pickle-free acquisition-time metadata."""
    import numpy as np

    state = normalization.state_dict()
    np.savez_compressed(
        path, **{k: v.numpy() if torch.is_tensor(v) else v for k, v in state.items()}
    )


def load_normalization(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        return Normalization(
            torch.from_numpy(data["incident_counts"].copy()),
            torch.from_numpy(data["factor"].copy()),
            count_floor=float(data["count_floor"]),
            transmission_min=float(data["transmission_min"]),
            transmission_max=float(data["transmission_max"]),
        )


def corrected_line_integrals(
    values, *, domain, incident_counts, scatter_counts, normalization=None
):
    """Explicit pre-correction: -log((counts - scatter) / incident).

    Scatter must be estimated externally (e.g. from a current volume). Return
    a valid-pixel mask as well; zero placeholders are not valid FDK samples.
    No upper transmission clipping is applied, so noisy air rays may be negative.
    """
    counts, valid = decode_counts(values, domain=domain, normalization=normalization)
    incident = _positive(incident_counts, "incident_counts").to(counts)
    scatter = _tensor(scatter_counts).to(counts)
    if not torch.isfinite(scatter).all() or (scatter < 0).any():
        raise ValueError("scatter_counts must be finite nonnegative")
    primary = counts - scatter
    valid = valid & torch.isfinite(primary) & (primary > 0)
    log = -torch.log(primary.clamp_min(torch.finfo(counts.dtype).tiny) / incident)
    return torch.where(valid, log, 0), valid
