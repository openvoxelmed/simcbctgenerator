"""Scanner presets and repeatable projection-domain CBCT experiments."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import SimpleITK as sitk
import torch

from .correction import correct_water, scatter_estimate, subtract_scatter
from .utils.config import CBCTSystemConfig, MotionConfig, Vendor


SCANNERS = {"elekta_xvi": Vendor.ELEKTA, "varian_obi": Vendor.VARIAN}
QUALITY = {
    "fast": dict(polychromatic=False, scatter_model="flat"),
    "balanced": dict(polychromatic=True, scatter_model="qmc"),
    "reference": dict(
        polychromatic=True,
        scatter_model="qmc",
        scatter_view_step=1,
        scatter_photons=16384,
    ),
}


def scanner_config(scanner: str, quality: str = "balanced") -> CBCTSystemConfig:
    """Resolve a fixed scanner setup. Quality controls sampling, not scanner identity."""
    if scanner not in SCANNERS or quality not in QUALITY:
        raise ValueError(
            f"Choose scanner from {tuple(SCANNERS)} and quality from {tuple(QUALITY)}"
        )
    return CBCTSystemConfig.for_vendor(SCANNERS[scanner]).with_physics(
        **QUALITY[quality],
        scatter_correction=True,
        water_correction=QUALITY[quality]["polychromatic"],
    )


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

    def save(self, path: str | Path):
        """Store a replayable acquisition without Python object pickles."""
        if self.config.has_xml_geometry:
            raise ValueError("Portable archives currently require fixed geometry")
        with Path(path).open("wb") as stream:
            np.savez(
                stream,
                version=1,
                config=self.config.model_dump_json(),
                frames=self.frames,
                incident=self.incident,
                open_beam=self.open_beam,
                scatter=self.scatter,
                coefficients=self.coefficients,
                seed=str(self.seed) if self.seed is not None else "",
                motion=self.motion.model_dump_json() if self.motion else "",
            )

    @classmethod
    def load(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as data:
            if data["version"].item() != 1:
                raise ValueError("Unsupported acquisition format")
            motion = data["motion"].item()
            seed = data["seed"].item()
            return cls(
                CBCTSystemConfig.model_validate_json(data["config"].item()),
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
            scatter_correction = not p.no_scatter
        if beam_hardening_correction is None:
            beam_hardening_correction = p.polychromatic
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
        self, *, scatter_correction=None, beam_hardening_correction=None, gpu=True
    ):
        from .cbct_reconstruction import SyntheticCBCTReconstruction

        lines = self.line_integrals(
            scatter_correction=scatter_correction,
            beam_hardening_correction=beam_hardening_correction,
            device="cuda" if gpu else "cpu",
        )
        return SyntheticCBCTReconstruction(self.config, gpu=gpu).reconstruct_array(
            lines
        )


class Simulator:
    """Acquire one detector stack and reconstruct it with independent corrections."""

    def __init__(self, scanner="elekta_xvi", quality="balanced", *, config=None):
        self.config = config if config is not None else scanner_config(scanner, quality)

    @torch.no_grad()
    def acquire(
        self,
        ct: sitk.Image,
        *,
        motion: MotionConfig | None = None,
        motion_surrogate=None,
        scatter=None,
        noise=None,
        seed=None,
    ) -> Acquisition:
        from .generate_projections import DRRGenerator
        from .generate_4d_ct import FourDCTGenerator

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

        if isinstance(motion_surrogate, dict):
            motion_surrogate = {
                key: align(mask) for key, mask in motion_surrogate.items()
            }
        elif motion_surrogate is not None:
            motion_surrogate = align(motion_surrogate)
        origin = -(np.asarray(ct.GetSize()) - 1) * np.asarray(ct.GetSpacing()) / 2
        ct.SetOrigin(origin.tolist())
        patient = SimpleNamespace(
            ct_image=ct,
            ct_array=sitk.GetArrayFromImage(ct),
            iso_center=np.zeros(3),
            motion_surrogate=motion_surrogate,
        )
        cfg = CBCTSystemConfig.model_validate(self.config.model_dump())
        p = cfg.physics
        if scatter is None:
            scatter = not p.no_scatter
        if noise is None:
            noise = not p.no_noise
        p.no_noise, p.no_scatter = not noise, not scatter
        p.scatter_correction = p.water_correction = False
        if min(p.scatter_view_step, p.scatter_orders, p.scatter_photons) < 1:
            raise ValueError("Scatter sampling parameters must be positive")
        if p.polychromatic or (scatter and p.scatter_model == "qmc"):
            if p.T1 is None or p.T2 is None or p.T1 >= p.T2:
                raise ValueError("Expected T1 < T2")
        dynamic = None
        if motion is not None:
            dynamic = FourDCTGenerator(motion)
            dynamic.initialize(patient)
        drr = DRRGenerator(None, cfg)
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
