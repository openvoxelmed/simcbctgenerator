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

"""Generate 4D CT images by deforming the patient CT with a momo motion model."""

import logging
from math import pi

import numpy as np
import SimpleITK as sitk
import torch
from momo import Periodic, warp_volume
from momo.heuristics import ThoraxParameters, abdomen_motion, pelvis_motion, thorax_motion

from simcbctgenerator.utils import log_time
from simcbctgenerator.utils.config import MotionConfig

logger = logging.getLogger(__name__)

DEFAULT_HEART_AMPLITUDE = 3.0


def _mask(image: sitk.Image, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(sitk.GetArrayFromImage(image)).to(device) != 0


class FourDCTGenerator:
    """Generator for 4D CT with respiratory (and cardiac) motion simulation."""

    def __init__(self, motion_config: MotionConfig, device: str | torch.device = "cuda"):
        self.motion_config = motion_config
        self.device = torch.device(device)
        self.rng = np.random.default_rng(motion_config.seed)
        self.model = None
        self.resampledVolumeGPU = None

    def initialize(self, patient):
        self.patient = patient
        self.create_motion_deformation()

    def _validate_and_generate_surrogate(self):
        """Resolve only the anatomy consumed by momo. Explicit masks win per organ."""
        region = self.motion_config.motion_type.name
        required = {
            "PELVIS": ("bowel",),
            "THORAX": ("lung", "heart", "spine"),
            "ABDOMEN": ("lung", "heart", "spine", "bowel"),
        }[region]
        masks = {k.lower(): v for k, v in getattr(self.patient, "mask_dictionary", {}).items()}
        supplied = self.patient.motion_surrogate
        if isinstance(supplied, sitk.Image):
            masks["bowel"] = supplied
        elif supplied is not None:
            masks.update({k.lower(): v for k, v in supplied.items()})
        missing = [k for k in required if k not in masks]
        if missing:
            if not getattr(self.patient, "auto_segment", True):
                raise ValueError(f"Missing motion masks for {region}: {', '.join(missing)}")
            from simcbctgenerator.organ_mask_generator import OrganMaskGenerator
            generator = OrganMaskGenerator(fast_mode=True, device="gpu")
            if "bowel" in missing:
                masks["bowel"], _ = generator.generate_motion_surrogate_mask(self.patient.ct_image, "PELVIS")
                missing.remove("bowel")
            if missing:
                generated = generator.generate_multi_organ_masks(self.patient.ct_image, missing)
                for key in missing:
                    masks[key] = generated[key]
        self.patient.motion_surrogate = (masks["bowel"] if region == "PELVIS"
                                         else {key: masks[key] for key in required})

    @log_time(logger)
    def create_motion_deformation(self):
        """Build the motion model once; the patient CT is its reference (zero signal) state."""
        self._validate_and_generate_surrogate()
        config, device = self.motion_config, self.device
        ct_image = self.patient.ct_image
        spacing = ct_image.GetSpacing()
        breathing = Periodic(config.time_per_breathing_cycle, config.phase_offset_breathing / (2 * pi))
        common = dict(breathing=breathing, reference_time=None)
        if config.motion_type != MotionConfig.MotionType.PELVIS:
            masks = {name: _mask(mask, device) for name, mask in self.patient.motion_surrogate.items()}
            lung = dict(parameters=ThoraxParameters(sliding=config.sliding_lung_motion),
                        lung_scale=config.lung_motion_scale,
                        lung_support=config.amplitude_breathing if config.lung_support is None else config.lung_support)
            common.update(
                heartbeat=Periodic(config.time_per_heartbeat_cycle, config.phase_offset_heart / (2 * pi)),
                heart_support=config.amplitude_heart if config.amplitude_heart is not None else DEFAULT_HEART_AMPLITUDE,
            )
        if config.motion_type != MotionConfig.MotionType.THORAX:
            ct = torch.from_numpy(sitk.GetArrayFromImage(ct_image).astype(np.float32)).to(device)

        if config.motion_type == MotionConfig.MotionType.PELVIS:
            surrogate = _mask(self.patient.motion_surrogate, device)
            model = pelvis_motion(ct, surrogate, spacing, amplitude=config.amplitude_breathing, **common)
        elif config.motion_type == MotionConfig.MotionType.THORAX:
            model = thorax_motion(masks["lung"], masks["heart"], masks["spine"], spacing,
                                  **lung, **common)
        elif config.motion_type == MotionConfig.MotionType.ABDOMEN:
            model = abdomen_motion(ct, masks["lung"], masks["heart"], masks["spine"], masks["bowel"], spacing,
                                   amplitude=config.amplitude_breathing, thorax_parameters=lung.pop("parameters"),
                                   **lung, **common)
        else:
            raise NotImplementedError('motion config type not implemented')

        self.model = model.requires_grad_(False)
        self._ct = torch.from_numpy(np.ascontiguousarray(self.patient.ct_array, dtype=np.float32)).to(device)[None, None]
        self._spacing = torch.tensor(spacing, dtype=torch.float32, device=device)
        self._identity = torch.eye(3, device=device)  # fields are along the image axes

    def dynamic_hu(self, i: int) -> torch.Tensor:
        t = i * self.motion_config.time_per_projection + self.rng.normal(0, self.motion_config.uncertainty)
        return self.warp_hu(t)

    def generate_dynamic_4d_CT(self, i: int) -> torch.Tensor:
        """Attenuation volume ``(D,H,W)`` at projection ``i``, with timing jitter."""
        t = i * self.motion_config.time_per_projection + self.rng.normal(0, self.motion_config.uncertainty)
        return self.get_4d_CT(t)

    @torch.no_grad()
    def get_4d_CT(self, t: float) -> torch.Tensor:
        """Attenuation volume ``(D,H,W)`` of the CT deformed to time ``t`` in seconds."""
        hu = self.warp_hu(t)
        self.resampledVolumeGPU = (hu.clamp(-1000.0, 3071.0) + 1000.0) / 53220.0
        return self.resampledVolumeGPU

    @torch.no_grad()
    def warp_hu(self, t: float) -> torch.Tensor:
        field = self.model(float(t))
        return warp_volume(self._ct, field[None], self._spacing, self._identity)[0, 0]

    def reset(self):
        self.resampledVolumeGPU = None
