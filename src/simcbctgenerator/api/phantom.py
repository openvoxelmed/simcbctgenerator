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

"""Image-space simulation using a measured water phantom."""

import numpy as np
import SimpleITK as sitk

from ..patient import Patient
from ..simulator import SimulationResult
from ..utils.config import PhantomConfig


class PhantomPipeline:
    """Apply measured phantom texture to a CT with a soft body boundary."""

    def __init__(self, config: PhantomConfig, *, native_grid=False):
        self.config = config
        phantom = sitk.DICOMOrient(
            sitk.ReadImage(config.phantom_path, sitk.sitkFloat32), "LPS"
        )
        centre = phantom.TransformContinuousIndexToPhysicalPoint(
            [(n - 1) / 2 for n in phantom.GetSize()]
        )
        phantom.SetOrigin((np.array(phantom.GetOrigin()) - centre).tolist())
        if not native_grid:
            phantom = sitk.Resample(
                phantom,
                size=[410, 410, 66],
                outputSpacing=[1.0, 1.0, 4.0],
                outputOrigin=[-204.5, -204.5, -130.0],
            )
        self.fov_mask = phantom != 0
        values = sitk.GetArrayFromImage(phantom)
        water = values > config.water_threshold
        if not water.any():
            raise ValueError("No phantom voxels above water_threshold")
        values = (values - values[water].mean()) * config.enhancement_factor
        values[~water | (values < config.lower_threshold)] = 0
        self.phantom = sitk.GetImageFromArray(values * config.intensity_factor)
        self.phantom.CopyInformation(phantom)

    def run(self, ct: sitk.Image | Patient, *, return_result=False):
        """Apply the measured phantom texture on the phantom grid."""
        if isinstance(ct, sitk.Image):
            ct = Patient.from_images(ct)
        aligned = sitk.Resample(
            ct.ct_image,
            self.phantom,
            sitk.Transform(),
            sitk.sitkLinear,
            -1024,
            sitk.sitkFloat32,
        )
        body = sitk.BinaryFillhole(aligned >= self.config.body_threshold)
        body = sitk.BinaryMorphologicalClosing(body, [2, 2, 2])
        weight = sitk.DiscreteGaussian(
            sitk.Cast(body, sitk.sitkFloat32), variance=self.config.gaussian_sigma**2
        )
        low, high = self.config.noise_range
        noise = sitk.AdditiveGaussianNoise(
            aligned * 0,
            standardDeviation=(high - low) / 6,
            mean=(low + high) / 2,
            seed=42,
        )
        image = aligned + self.phantom * weight + noise * (1 - weight) * (1 - weight)
        image = sitk.Cast(sitk.Mask(image, self.fov_mask, -1024), sitk.sitkInt16)
        return SimulationResult(image, self.fov_mask) if return_result else image
