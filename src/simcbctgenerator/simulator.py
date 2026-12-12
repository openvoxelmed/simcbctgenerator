"""Scanner presets and repeatable projection-domain CBCT experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .patient import Patient

import numpy as np
import SimpleITK as sitk
import torch

from .correction import correct_water, scatter_estimate, subtract_scatter
from .utils.config import CBCTSystemConfig, MotionConfig
from .utils.protocols import resolve_config


@dataclass
class SimulationResult:
    cbct: sitk.Image
    fov_mask: sitk.Image | None


@dataclass
class Acquisition:
    """Uncorrected uint16 detector frames plus calibration and simulated scatter counts."""

    config: CBCTSystemConfig
    frames: np.ndarray
    incident: np.ndarray
    open_beam: float
    scatter: np.ndarray
    coefficients: np.ndarray
    seed: int | None = None
    motion: MotionConfig | None = None

    def projection_image(self) -> sitk.Image:
        """Raw detector values on a centred panel, with view index along z."""
        image = sitk.GetImageFromArray(self.frames)
        x, y = self.config.pixel_size
        _, h, w = self.frames.shape
        image.SetSpacing((x, y, 1.0))
        image.SetOrigin((-(w - 1) * x / 2, -(h - 1) * y / 2, 0.0))
        return image

    def save(self, path: str | Path):
        """Store a replayable acquisition without Python object pickles."""
        if self.config.has_xml_geometry:
            raise ValueError("Portable archives currently require fixed geometry")
        with Path(path).open("wb") as stream:
            np.savez(
                stream,
                version=2,
                config=self.config.model_dump_json(),
                frames=self.frames,
                incident=self.incident,
                open_beam=self.open_beam,
                scatter=self.scatter,
                coefficients=self.coefficients,
                seed=str(self.seed) if self.seed is not None else "",
                motion=self.motion.model_dump_json() if self.motion else "",
            )

        self.save_settings(path)

    def save_settings(
        self, output, *, scatter_correction=None, beam_hardening_correction=None
    ):
        """Write a reusable system protocol next to a saved acquisition or reconstruction."""
        p = self.config.physics
        resolved = self.config.with_physics(
            scatter_correction=p.scatter_correction and not p.no_scatter
            if scatter_correction is None
            else scatter_correction,
            water_correction=p.water_correction and p.polychromatic
            if beam_hardening_correction is None
            else beam_hardening_correction,
        )
        Path(str(output) + ".simulation.yaml").write_text(
            resolved.to_yaml(), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as data:
            version = data["version"].item()
            if version not in (1, 2):
                raise ValueError("Unsupported acquisition format")
            motion = data["motion"].item()
            seed = data["seed"].item()
            config = CBCTSystemConfig.model_validate_json(data["config"].item())
            if version == 1:
                # The first alpha always cleared both flags before saving.
                config.physics.scatter_correction = not config.physics.no_scatter
                config.physics.water_correction = config.physics.polychromatic
            return cls(
                config,
                data["frames"],
                data["incident"],
                data["open_beam"].item(),
                data["scatter"],
                data["coefficients"],
                int(seed) if seed else None,
                MotionConfig.model_validate_json(motion) if motion else None,
            )

    @torch.no_grad()
    def line_integrals(
        self, *, scatter_correction=None, beam_hardening_correction=None, device="cuda"
    ):
        """Apply corrections to a copy, then convert detector values to negative log transmission."""
        p = self.config.physics
        if scatter_correction is None:
            scatter_correction = p.scatter_correction and not p.no_scatter
        if beam_hardening_correction is None:
            beam_hardening_correction = p.water_correction and p.polychromatic
        if scatter_correction and p.no_scatter:
            raise ValueError("No scatter was simulated")
        if beam_hardening_correction and not p.polychromatic:
            raise ValueError("Water correction requires polychromatic acquisition")
        result = np.empty(self.frames.shape, dtype=np.float32)
        incident = torch.as_tensor(self.incident, device=device)
        coeff = torch.as_tensor(self.coefficients, device=device)
        step = p.scatter_view_step if p.scatter_model == "qmc" else 1
        for start in range(0, len(result), step):
            block = slice(start, start + step)
            values = torch.as_tensor(
                self.frames[block], device=device, dtype=torch.float64
            )
            if scatter_correction:
                counts = torch.as_tensor(
                    self.scatter[start // step], device=device, dtype=torch.float64
                )
                if counts.ndim == 0:
                    estimate = counts * p.scatter_correction_fraction
                else:
                    estimate = scatter_estimate(
                        counts,
                        fraction=p.scatter_correction_fraction,
                        sigma_px=p.scatter_correction_sigma_mm
                        / self.config.pixel_size[0],
                    )
                values = subtract_scatter(
                    values,
                    estimate * self.open_beam / incident,
                    floor=p.scatter_correction_floor,
                )
            if beam_hardening_correction:
                values = correct_water(values, self.open_beam, coeff)
            result[block] = (
                (-torch.log(values.clamp_min(1) / self.open_beam)).float().cpu().numpy()
            )
        return result

    def reconstruct(
        self,
        *,
        scatter_correction=None,
        beam_hardening_correction=None,
        gpu=True,
        return_result=False,
    ):
        from .cbct_reconstruction import SyntheticCBCTReconstruction

        lines = self.line_integrals(
            scatter_correction=scatter_correction,
            beam_hardening_correction=beam_hardening_correction,
            device="cuda" if gpu else "cpu",
        )
        recon = SyntheticCBCTReconstruction(self.config, gpu=gpu)
        image = recon.reconstruct_array(lines)
        return SimulationResult(image, recon.fov_img) if return_result else image


class Simulator:
    """Acquire one detector stack and reconstruct it with independent corrections."""

    def __init__(
        self,
        scanner: str | None = None,
        quality: str | None = None,
        *,
        protocol: str | Path | None = None,
        config: CBCTSystemConfig | None = None,
        mas: float | None = None,
        kv: float | None = None,
        detector_offset: float | None = None,
    ):
        """Select a scanner or protocol and optionally override mAs per view, kV and offset in mm."""
        self.config = resolve_config(
            scanner, quality, protocol, config, mas, kv, detector_offset
        )

    @classmethod
    def from_metadata(cls, metadata_yaml, *, geometry_xml=None, **options):
        """Overlay measured panel, exposure and volume data on a scanner setup."""
        from .utils.physics_config import (
            load_cbct_physics_from_yaml,
            load_geometry_from_yaml,
        )

        system_config = cls(**options).config
        if metadata_yaml is not None:
            # Measured exposure and panel dimensions override the selected scanner.
            physics = load_cbct_physics_from_yaml(Path(metadata_yaml))
            geometry = load_geometry_from_yaml(Path(metadata_yaml))
            system_config = resolve_config(
                config=system_config, mas=physics.mAs, kv=physics.kv
            )
            system_config = system_config.with_geometry(
                detector_offset=geometry["detector_offset_x"],
                detector_size_h=geometry["detector_size_h"],
                detector_size_w=geometry["detector_size_w"],
                detector_pixels_h=geometry["detector_pixels_h"],
                detector_pixels_w=geometry["detector_pixels_w"],
            ).with_reconstruction_volume(
                recon_size=geometry["recon_size"],
                recon_origin=geometry["recon_origin"],
                recon_spacing=geometry["recon_spacing"],
            )

        if geometry_xml is not None:
            system_config = system_config.with_geometry(
                geometry_xml_path=str(Path(geometry_xml))
            )

        return cls(config=system_config)

    def run(
        self,
        ct: sitk.Image | Patient,
        *,
        scatter_correction=None,
        beam_hardening_correction=None,
        return_result=False,
        **acquire_options,
    ) -> sitk.Image | SimulationResult:
        """Acquire and reconstruct a single CBCT without saving intermediate files."""
        return self.acquire(ct, **acquire_options).reconstruct(
            return_result=return_result,
            scatter_correction=scatter_correction,
            beam_hardening_correction=beam_hardening_correction,
        )

    @torch.no_grad()
    def acquire(
        self,
        ct: sitk.Image | Patient,
        *,
        motion: MotionConfig | None = None,
        motion_surrogate=None,
        contrast_mask=None,
        auto_segment: bool | None = None,
        scatter=None,
        noise=None,
        seed=None,
    ) -> Acquisition:
        from .generate_projections import DRRGenerator
        from .generate_4d_ct import FourDCTGenerator

        source = None
        if not isinstance(ct, sitk.Image):
            source = ct
            ct = source.ct_image
            if motion_surrogate is None:
                motion_surrogate = source.motion_surrogate
        if ct.GetDimension() != 3 or ct.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError("Expected a scalar 3D CT in HU")
        ct = sitk.DICOMOrient(sitk.Cast(ct, sitk.sitkFloat32), "LPS")
        if not np.allclose(ct.GetDirection(), np.eye(3).ravel(), atol=1e-5):
            raise ValueError(
                "Resample oblique CT to an axis-aligned LPS grid before acquisition"
            )

        def align(mask):
            mask = sitk.DICOMOrient(mask, "LPS")
            if not mask.IsSameImageGeometryAs(ct):
                raise ValueError("Motion masks must share the CT grid")
            return mask

        if contrast_mask is not None:
            from .preprocessing.contrast import correct_contrast

            ct = correct_contrast(ct, align(contrast_mask))
        if isinstance(motion_surrogate, dict):
            motion_surrogate = {
                key: align(mask) for key, mask in motion_surrogate.items()
            }
        elif motion_surrogate is not None:
            motion_surrogate = align(motion_surrogate)
        if source is None:
            origin = -(np.asarray(ct.GetSize()) - 1) * np.asarray(ct.GetSpacing()) / 2
            ct.SetOrigin(origin.tolist())
        patient = SimpleNamespace(
            ct_image=ct,
            ct_array=sitk.GetArrayFromImage(ct),
            iso_center=np.zeros(3),
            motion_surrogate=motion_surrogate,
            mask_dictionary=source.mask_dictionary if source is not None else {},
            auto_segment=getattr(source, "auto_segment", True)
            if auto_segment is None
            else auto_segment,
        )
        cfg = CBCTSystemConfig.model_validate(self.config.model_dump())
        p = cfg.physics
        if scatter is None:
            scatter = not p.no_scatter
        if noise is None:
            noise = not p.no_noise
        p.no_noise, p.no_scatter = not noise, not scatter
        dynamic = None
        if motion is not None:
            dynamic = FourDCTGenerator(motion)
            dynamic.initialize(patient)
        drr = DRRGenerator(cfg)
        drr.convert_patient_volume(patient)
        drr.set_projector(patient.iso_center, prepare_water=p.polychromatic)
        rng = None if seed is None else torch.Generator(device="cuda").manual_seed(seed)
        frames = np.empty(
            (len(cfg.effective_angles), cfg.detector_pixels_h, cfg.detector_pixels_w),
            np.uint16,
        )
        if not scatter:
            maps = np.empty(0)
        elif p.scatter_model == "flat":
            maps = np.zeros(len(frames))
        else:
            blocks = (len(frames) + p.scatter_view_step - 1) // p.scatter_view_step
            maps = np.empty((blocks, *frames.shape[1:]), dtype=np.float32)
        for i, (frame, lines, counts) in enumerate(drr.frames(dynamic, rng)):
            frames[i] = frame.cpu().numpy()
            if scatter and p.scatter_model == "flat":
                maps[i] = drr.acquisition.components(lines)[2][0, 0].item()
            elif counts is not None and i % p.scatter_view_step == 0:
                maps[i // p.scatter_view_step] = counts.cpu().numpy()
        beam = drr.acquisition.open_beam_value(
            p.saturation_factor, raw_clipping=p.saturation_mode == "raw"
        )
        coefficients = (
            drr.water_coefficients.cpu().numpy() if p.polychromatic else np.empty(0)
        )
        return Acquisition(
            cfg,
            frames,
            drr.acquisition.incident().cpu().numpy(),
            beam,
            maps,
            coefficients,
            seed,
            motion,
        )

    @staticmethod
    def reconstruct(acquisition: Acquisition, **options):
        return acquisition.reconstruct(**options)
