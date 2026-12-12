"""Shared differentiable intensity acquisition, stored as uint16 detector values.

Matches the simulator's empirical fluence and percentile-scatter model. This
is not a spatially varying spectral bowtie model. Spectral projection, when
used, supplies the effective line integral upstream of this module.
"""

import math

import torch
from torch import nn

UINT16_CEILING = 65535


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


def to_uint16(counts, photons_per_unit):
    """Round and clip counts to uint16 detector units with straight-through gradients."""
    counts = _tensor(counts)
    values = counts / _positive(photons_per_unit, "photons_per_unit").to(counts)
    values = values + (values.round() - values).detach()
    return values.clamp(0, UINT16_CEILING)


def from_uint16(values, photons_per_unit):
    """Return (counts, valid); 0 is photon-starved and 65535 is censored."""
    values = _tensor(values).detach()
    scale = _positive(photons_per_unit, "photons_per_unit").detach().to(values)
    valid = torch.isfinite(values) & (values > 0) & (values < UINT16_CEILING)
    return values * scale, valid


def line_integrals_from_uint16(values):
    """RTK's uint16 conversion: -log(max(values, 1) / 65535)."""
    return -torch.log(_tensor(values).clamp_min(1) / UINT16_CEILING)


def sample_poisson(mean, *, noise_gradient=True, generator=None):
    """Poisson draw of mean; noise_gradient=False freezes the noise realization."""
    fixed = mean.detach()
    sample = torch.poisson(fixed.clamp_min(0), generator=generator)
    # Straight-through gradient: the value is the sample, the gradient that of the mean.
    slope = 1.0
    if noise_gradient:
        # Poisson noise scales with sqrt(mean): d(noise)/d(mean) = noise / (2 * mean).
        slope = 1 + (sample - fixed) / (2 * fixed.clamp_min(torch.finfo(fixed.dtype).tiny))
    return sample + (mean - fixed) * slope


def _interp(x, xp, fp):
    """1-D linear interpolation of (xp, fp) at x, constant beyond the ends."""
    index = torch.searchsorted(xp, x).clamp(1, len(xp) - 1)
    weight = ((x - xp[index - 1]) / (xp[index] - xp[index - 1])).clamp(0, 1)
    return fp[index - 1] + weight * (fp[index] - fp[index - 1])


def _measured_profile(config):
    """The configured XVI profile, positioned in BeamProfile's x = u + detector_offset frame."""
    g = config.geometry
    positions, values = read_xvi_beam_profile(config.bp_file, config.pixel_size[0] * g.detector_pixels_w)
    return positions + g.detector_offset, values


def read_xvi_beam_profile(path, panel_width_mm):
    """Column positions (mm, panel centre = 0) and median profile of an XVI BeamProfile_*.raw.

    The file is a square float32 image over the full panel (e.g. 512 x 512); the bowtie
    varies along the columns only, so the profile is the median over the central rows.
    The detector offset of the simulator's convention is added by the caller via x_mm.
    """
    import numpy as np

    data = np.fromfile(path, dtype=np.float32)
    side = int(round(data.size ** 0.5))
    image = data.reshape(side, side).astype(np.float64)
    values = np.median(image[side // 2 - side // 10: side // 2 + side // 10], axis=0)
    positions = (np.arange(side) - (side - 1) / 2) * panel_width_mm / side
    return positions, values


class BeamProfile(nn.Module):
    """The simulator's Gaussian/floor or normalized double-sigmoid profile, times an optional bowtie.

    x_mm is explicit to avoid guessing detector offsets or pixel conventions.
    legacy() preserves the simulator's inclusive linspace at detector edges.
    The parametric profile is the open-field falloff (F0 flood). ``measured`` =
    (positions_mm, values) is the bowtie's relative transmission along the detector
    columns, e.g. an XVI beam profile = F1/F0 flood ratio (see ``read_xvi_beam_profile``);
    the incident profile is their product.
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
        measured=None,
    ):
        super().__init__()
        x = _tensor(x_mm)
        if x.ndim != 1 or not x.numel() or not torch.isfinite(x).all() or rows < 1:
            raise ValueError("x_mm must be a finite vector and rows positive")
        if (
            kind not in ("gaussian", "double_sigmoid", "flat")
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
        if measured is not None:
            positions, values = (_tensor(v).to(x) for v in measured)
            self.register_buffer("measured", _interp(x, positions, values / values.max()))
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

    @classmethod
    def from_system_config(cls, config):
        """Build the legacy detector profile from a CBCTSystemConfig."""
        g = config.geometry
        physics = getattr(config, "physics", None)
        if getattr(physics, "beam_model", "parametric") == "physical":
            return cls.physical(config)
        return cls.legacy(
            rows=g.detector_pixels_h,
            columns=g.detector_pixels_w,
            pixel_size_mm=config.pixel_size[0],
            offset_mm=g.detector_offset,
            amplitude=config.bp_amplitude,
            std=config.bp_std,
            floor=config.bp_floor,
            kind="double_sigmoid" if config.bp_ds_slope1 != 0 else "gaussian",
            measured=_measured_profile(config) if getattr(config, "bp_file", None) else None,
            ds_Afloor=config.bp_ds_Afloor,
            ds_edge1=config.bp_ds_edge1,
            ds_slope1=config.bp_ds_slope1,
            ds_edge2=config.bp_ds_edge2,
            ds_slope2=config.bp_ds_slope2,
        )

    @classmethod
    def physical(cls, config):
        """Open field and bowtie from simcbctgenerator.beam, times bp_amplitude."""
        from simcbctgenerator.beam import column_beam
        from simcbctgenerator.utils.physics_config import cached_spectral_data

        g = config.geometry
        flat = cls.legacy(rows=g.detector_pixels_h, columns=g.detector_pixels_w, pixel_size_mm=config.pixel_size[0],
                          offset_mm=g.detector_offset, amplitude=config.bp_amplitude, kind="flat")
        energies = cached_spectral_data(config).energies_kev
        profile, _ = column_beam(config, flat.x_mm.numpy(), energies)
        return cls(flat.x_mm, g.detector_pixels_h, amplitude=config.bp_amplitude, kind="flat",
                   measured=(flat.x_mm, torch.as_tensor(profile)))

    def bowtie(self):
        """The bowtie factor alone (rows, columns), 1 everywhere without a measured profile."""
        factor = self.measured if hasattr(self, "measured") else torch.ones_like(self.x_mm)
        factor = factor.reshape(-1, self.binning).mean(-1)
        return factor[None].expand(self.rows // self.binning, -1)

    def forward(self):
        if self.kind == "flat":
            profile = self.log_amplitude.exp() * torch.ones_like(self.x_mm)
        elif self.kind == "gaussian":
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
        if hasattr(self, "measured"):
            profile = profile * self.measured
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
    Scatter and noise gradients are switchable per call; uint16 rounding is straight-through.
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

    def components(self, line_integrals, *, scatter_gradient=True, scatter=None):
        """Incident, primary and scatter counts; ``scatter`` (H,W) replaces the flat model."""
        if line_integrals.ndim != 2 or tuple(line_integrals.shape) != tuple(
            self.incident().shape
        ):
            raise ValueError("line_integrals must match the (rows,columns) detector")
        incident = self.incident().to(line_integrals)
        transmission = torch.exp(-line_integrals)
        primary = incident * transmission
        if scatter is not None:
            scatter = scatter.to(primary) if scatter_gradient else scatter.detach().to(primary)
        elif self.scatter_enabled:
            attenuated = primary[transmission < 0.5]
            baseline = (
                torch.quantile(attenuated, 0.05) if attenuated.numel() else primary.new_zeros(())
            )
            scatter = self.log_spr.exp() * baseline
            if not scatter_gradient:
                scatter = scatter.detach()
        else:
            scatter = torch.zeros_like(incident)
        return incident, primary, torch.broadcast_to(scatter, primary.shape)

    def mean_counts(self, line_integrals, *, scatter_gradient=True, scatter=None):
        _, primary, scatter = self.components(
            line_integrals, scatter_gradient=scatter_gradient, scatter=scatter
        )
        return primary + scatter

    def photons_per_unit(self, saturation_factor=1.0):
        """Photons per detector unit, placing open beam at saturation_factor * 65535."""
        saturation = _positive(saturation_factor, "saturation_factor")
        return self.incident() / (saturation.to(self.incident()) * UINT16_CEILING)

    def sample_counts(
        self,
        line_integrals,
        *,
        noise=True,
        noise_gradient=True,
        scatter_gradient=True,
        generator=None,
        scatter=None,
    ):
        """Poisson counts; the switches choose whether scatter and noise carry gradients."""
        mean = self.mean_counts(line_integrals, scatter_gradient=scatter_gradient, scatter=scatter)
        if not noise:
            return mean
        return sample_poisson(mean, noise_gradient=noise_gradient, generator=generator)

    def detector_values(
        self,
        line_integrals,
        *,
        saturation_factor=1.0,
        noise=True,
        noise_gradient=True,
        scatter_gradient=True,
        generator=None,
        scatter=None,
        raw_clipping=False,
    ):
        """Differentiable uint16-valued, flood-field corrected detector frame for one view.

        By default the open beam reads saturation_factor * 65535 in every pixel before the
        uint16 clip. With ``raw_clipping`` the panel clips raw counts instead (open beam at the
        brightest pixel = saturation_factor * 65535), so pixels behind a thick bowtie do not
        clip; the frame is then flood-corrected and stored with the open beam at
        ``open_beam_value(saturation_factor, raw_clipping=True)``.
        """
        counts = self.sample_counts(
            line_integrals,
            noise=noise,
            noise_gradient=noise_gradient,
            scatter_gradient=scatter_gradient,
            generator=generator,
            scatter=scatter,
        )
        if not raw_clipping:
            return to_uint16(counts, self.photons_per_unit(saturation_factor))
        incident = self.incident().to(counts)
        relative = incident / incident.max()
        open_beam = self.open_beam_value(saturation_factor, raw_clipping=True)
        values = to_uint16(counts, incident / open_beam)
        return torch.minimum(values, (UINT16_CEILING * relative.min() / relative).floor())

    def open_beam_value(self, saturation_factor=1.0, *, raw_clipping=False):
        """Stored value of the unattenuated beam before clipping: the reconstruction's I0."""
        saturation = float(_positive(saturation_factor, "saturation_factor"))
        if not raw_clipping:
            return saturation * UINT16_CEILING
        incident = self.incident()
        return saturation * UINT16_CEILING * float(incident.min() / incident.max())

    def nll(self, line_integrals, counts, *, likelihood="poisson", scatter_gradient=True):
        mean = self.mean_counts(line_integrals, scatter_gradient=scatter_gradient).clamp_min(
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
        p = config.physics
        fluence = (
            p.mAs
            * photon_flux
            * config.pixel_size[0]
            * config.pixel_size[1]
            * p.photon_gain
        )
        return cls(
            BeamProfile.from_system_config(config),
            fluence,
            spr=p.spr,
            scatter_enabled=not p.no_scatter,
        )


def corrected_line_integrals(
    values, *, photons_per_unit, incident_counts, scatter_counts
):
    """Explicit pre-correction of uint16 values: -log((counts - scatter) / incident).

    Scatter must be estimated externally (e.g. from a current volume). Return
    a valid-pixel mask as well; zero placeholders are not valid FDK samples.
    No upper transmission clipping is applied, so noisy air rays may be negative.
    """
    counts, valid = from_uint16(values, photons_per_unit)
    incident = _positive(incident_counts, "incident_counts").to(counts)
    scatter = _tensor(scatter_counts).to(counts)
    if not torch.isfinite(scatter).all() or (scatter < 0).any():
        raise ValueError("scatter_counts must be finite nonnegative")
    primary = counts - scatter
    valid = valid & torch.isfinite(primary) & (primary > 0)
    log = -torch.log(primary.clamp_min(torch.finfo(counts.dtype).tiny) / incident)
    return torch.where(valid, log, 0), valid
