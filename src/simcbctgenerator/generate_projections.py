###############################################################################
# simcbctgenerator
#
# Copyright 2025 Lukas Zimmermann and Michael Rauter
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###############################################################################

"""Module for generating Digitally Reconstructed Radiographs (DRRs) from CT volumes."""

from simcbctgenerator.projector import CBCT, geo
from simcbctgenerator.projector.nanodrr import NanoProjector
from simcbctgenerator.utils.config import CBCTSystemConfig
from simcbctgenerator.utils.physics_config import bowtie_spectrum, photon_flux, generate_spectral_data, spectral_settings
import numpy as np
from tqdm import tqdm
import logging
import torch
from simcbctgenerator.acquisition import SharedAcquisition
from simcbctgenerator.scatter import QMCScatter
from simcbctgenerator.correction import water_correction_coefficients



logger = logging.getLogger(__name__)


class DRRGenerator:
    """Generator for Digitally Reconstructed Radiographs (DRRs) from CT volumes."""

    scatter: QMCScatter | None = None  # set by set_projector when scatter_model == "qmc"
    water_coefficients: torch.Tensor | None = None  # set by set_projector when water_correction is on

    def __init__(self, system_config: CBCTSystemConfig):
        self.system_config = system_config
        self.projector: NanoProjector = None
        self.lps_from_ijk: geo.FrameTransform = None
        self._define_scatter()

        # Spectral data (generated once, reused for all projections): polychromatic
        # projection uses it, and so does QMC scatter even for monochromatic projection.
        physics = self.system_config.physics
        self.qmc_scatter = physics.scatter_model == "qmc" and not physics.no_scatter
        spectral = None
        if physics.polychromatic or self.qmc_scatter:
            logger.info('Generating spectral data...')
            spectral = generate_spectral_data(**spectral_settings(self.system_config))
        self.spectral_data = spectral if physics.polychromatic else None
        self.scatter_spectral = spectral

    def set_projector(self, iso_center:np.ndarray = np.array([0,0,0]), *, prepare_water=False):
        # Get initial offset (first projection or fixed offset)
        initial_offset_x = self.system_config.geometry.detector_offset
        initial_offset_y = 0.0
        if self.system_config.has_xml_geometry:
            # XML offsets are in RTK convention, negate for DRR
            xml_offset_x, xml_offset_y = self.system_config.get_offset_at_index(0)
            initial_offset_x = -xml_offset_x
            initial_offset_y = -xml_offset_y

        self.cbct = CBCT(
        beta=0.0,
        isocenter=iso_center,
        source_to_detector_distance=self.system_config.effective_source_detector_distance,
        source_to_isocenter_vertical_distance=self.system_config.effective_source_origin_distance,
        pixel_size=self.system_config.pixel_size,
        sensor_height=self.system_config.geometry.detector_pixels_h,
        sensor_width=self.system_config.geometry.detector_pixels_w,
        detector_offset_x=initial_offset_x,
        detector_offset_y=initial_offset_y
        )

        self.projector = None

        # Convert T1/T2 from HU to density units (same conversion as volume)
        T1_density = 0.0
        T2_density = 0.0
        if self.spectral_data is not None:
            mu_ref = self.spectral_data.mu_ref_water
            T1_density = mu_ref * (self.system_config.physics.T1 + 1000.0) / 10000.0
            T2_density = mu_ref * (self.system_config.physics.T2 + 1000.0) / 10000.0

        self.acquisition.to(self.density.device)
        pixel_spectrum = None
        physics = self.system_config.physics
        if self.spectral_data is not None and physics.beam_model == "physical":
            from simcbctgenerator.beam import column_beam
            _, weights = column_beam(self.system_config, self.acquisition.beam.x_mm.cpu().numpy(), self.spectral_data.energies_kev)
            pixel_spectrum = torch.as_tensor(weights.T, dtype=torch.float32, device=self.density.device)[:, None, :]
            pixel_spectrum = pixel_spectrum.expand(-1, self.system_config.geometry.detector_pixels_h, -1)
        elif self.spectral_data is not None and physics.bowtie_spectral:
            pixel_spectrum = bowtie_spectrum(self.spectral_data, self.acquisition.beam.bowtie().detach())
        self.projector = NanoProjector(
            self.density,
            self.lps_from_ijk.data,
            sdd=self.cbct.source_to_detector_distance,
            spectral_data=self.spectral_data,
            T1=T1_density,
            T2=T2_density,
            pixel_spectrum=pixel_spectrum,
        )

        self.water_coefficients = None
        if physics.water_correction and self.spectral_data is None:
            logger.warning('water_correction needs polychromatic projection; ignored')
        elif physics.water_correction or prepare_water:
            # One polynomial per detector column: the physical beam and the spectral bowtie
            # vary along the columns only, so the middle row's spectra stand for all rows.
            weights = (np.asarray(self.spectral_data.spectrum) if pixel_spectrum is None
                       else pixel_spectrum[:, pixel_spectrum.shape[1] // 2].cpu().numpy())
            open_beam = self.acquisition.open_beam_value(physics.saturation_factor,
                                                         raw_clipping=physics.saturation_mode == "raw")
            coefficients = water_correction_coefficients(weights, self.spectral_data.ratio_water,
                                                         max_line_integral=float(np.log(open_beam)))
            if coefficients.shape[1] == 1:
                coefficients = np.repeat(coefficients, self.system_config.geometry.detector_pixels_w, 1)
            self.water_coefficients = torch.as_tensor(coefficients, dtype=torch.float64, device=self.density.device)

        self.scatter, self._scatter_block = None, None
        if self.qmc_scatter:
            physics = self.system_config.physics
            mu_ref = self.scatter_spectral.mu_ref_water
            T1, T2 = (mu_ref * (t + 1000.0) / 10000.0 for t in (physics.T1, physics.T2))
            # QMCScatter takes attenuation at the spectrum's reference energy (mm^-1).
            self.scatter_scale = 1.0 if self.spectral_data is not None else mu_ref / 10.0 * 53.22
            self.scatter = QMCScatter(
                self.density * self.scatter_scale, self.lps_from_ijk.data, self.scatter_spectral, T1, T2,
                photons=physics.scatter_photons, orders=physics.scatter_orders,
            )

    def _drr_alpha(self, angle: float) -> float:
        return self.system_config.gantry_angle(angle)

    def create_projections(self, angle: float):
        """Create projection at specified angle.

        Args:
            angle: Gantry angle in degrees

        Returns:
            CUDA float32 line integrals (height, width)
        """
        self._move_to(angle)
        return self.projector.project(self.cbct.get_camera_projection())

    @torch.no_grad()
    def scatter_map(self, index: int, *, moving=False) -> torch.Tensor:
        """QMC scatter counts (height, width) for view ``index``.

        One map is computed per block of ``scatter_view_step`` views, at the block's
        middle angle for static CT or first angle for motion to match the CT time.
        """
        step = self.system_config.physics.scatter_view_step
        block = index // step
        if self._scatter_block != block:
            angles = self.system_config.effective_angles
            self._move_to(angles[min(block * step + (0 if moving else step // 2), len(angles) - 1)])
            self._scatter = self.scatter(
                self.cbct.get_camera_projection(), self.cbct.source_to_detector_distance,
                self.acquisition.incident().detach(),
            )
            self._scatter_block = block
        return self._scatter

    def _move_to(self, angle: float):
        """Place source and detector at a gantry angle (with per-angle XML offsets)."""
        alpha = self._drr_alpha(angle)
        # Get per-angle offsets by angle (not index) for proper XML geometry support
        if self.system_config.has_xml_geometry:
            offset_x, offset_y = self.system_config.get_offset_at_angle(angle)
            # XML offsets are in RTK convention, need to negate for DRR
            self.cbct.move_to(
                beta=90,
                alpha=alpha,
                detector_offset_x=-offset_x,
                detector_offset_y=-offset_y
            )
        else:
            self.cbct.move_to(beta=90, alpha=alpha)

    def attenuation(self, hu):
        scale = 53220.0 if self.spectral_data is None else 10000.0 / self.spectral_data.mu_ref_water
        return ((hu + 1000.0) / scale).clamp_min_(0).contiguous()

    @torch.no_grad()
    def frames(self, ct_generator=None, generator=None):
        """Yield detector values, line integrals and optional scatter counts."""
        step = self.system_config.physics.scatter_view_step if self.scatter is not None else 1
        for i, angle in enumerate(tqdm(self.system_config.effective_angles, desc="Projecting")):
            if ct_generator is not None:
                volume = self.attenuation(ct_generator.dynamic_hu(i))
                self.projector.update_volume(volume)
                if self.scatter is not None and i % step == 0:
                    self.scatter.update_volume(volume * self.scatter_scale)
            scatter = self.scatter_map(i, moving=ct_generator is not None) if self.scatter is not None else None
            lines = self.create_projections(angle)
            yield self.add_noise_and_scatter(lines, generator=generator, scatter=scatter), lines, scatter

    def convert_patient_volume(self, patient, origin=None):
        spacing = patient.ct_image.GetSpacing()
        ct = torch.as_tensor(patient.ct_array, dtype=torch.float32, device="cuda")
        self.density = self.attenuation(ct)

        # Use the center of the volume as the "world" coordinates. The origin is the (0, 0, 0) index of the volume in the world frame.
        if self.lps_from_ijk is None:
            if origin is not None:
                translation = origin
            else:
                translation = np.array(patient.ct_image.GetOrigin())#origin

            rotation = np.identity(3)*spacing

            transform = np.block([[rotation, translation.reshape((3,1))],
                                [0,0,0,1]])

            self.lps_from_ijk =geo.FrameTransform(transform)

    def _define_scatter(self):
        #incident_count requires pixel size, photon flux and mAs
        # Use config photon_flux if specified, otherwise compute via spekpy
        if self.system_config.physics.photon_flux is not None:
            flux = self.system_config.physics.photon_flux
        else:
            logger.info('Computing photon flux via spekpy...')
            flux = photon_flux(self.system_config)
        self.acquisition = SharedAcquisition.from_system_config(self.system_config, photon_flux=flux)
        self.incident_count = self.acquisition.incident().detach().numpy()

    def add_noise_and_scatter(self, proj: torch.Tensor, *, generator: torch.Generator | None = None,
                              scatter_gradient: bool = True, noise_gradient: bool = True,
                              scatter: torch.Tensor | None = None) -> torch.Tensor:
        """Differentiable uint16-valued detector frame; open beam reads saturation_factor * 65535.

        ``scatter`` (height, width) counts replace the flat scatter model, e.g. ``scatter_map(i)``.
        """
        physics = self.system_config.physics
        return self.acquisition.detector_values(
            proj, saturation_factor=physics.saturation_factor,
            noise=not physics.no_noise, generator=generator,
            scatter_gradient=scatter_gradient, noise_gradient=noise_gradient, scatter=scatter,
            raw_clipping=getattr(physics, "saturation_mode", "flood") == "raw",
        )
