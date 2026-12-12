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

"""High-level API for CT-CBCT registration and regression dataset generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import SimpleITK as sitk
import numpy as np
from dataclasses import dataclass, field
from ..simulator import Simulator
from ..patient import Patient
from simcbctgenerator.registration import (
    RegistrationConfig,
    RegistrationEngine,
    assert_docker_prerequisites,
)

from simcbctgenerator.utils.fov import create_circular_mask_per_slice

logger = logging.getLogger(__name__)


def _create_fov_mask(cbct_image: sitk.Image) -> sitk.Image:
    cbct_array = sitk.GetArrayFromImage(cbct_image)
    mask_array = (cbct_array != -1024).astype(np.uint8)

    mask_image = sitk.GetImageFromArray(mask_array)
    mask_image.CopyInformation(cbct_image)

    # Morphological closing + erosion/dilation to get a clean boundary
    mask_closed = sitk.BinaryMorphologicalClosing(mask_image, (12, 12, 0))
    erod_mask = sitk.ErodeObjectMorphology(mask_closed, (1, 1, 0))
    dil_mask = sitk.DilateObjectMorphology(erod_mask, (10, 10, 1))
    boundary = sitk.BinaryContour(dil_mask)
    if not sitk.GetArrayViewFromImage(boundary).any():
        return mask_image

    return create_circular_mask_per_slice(boundary)


def _crop_to_mask(
    images: Dict[str, sitk.Image],
    mask: sitk.Image,
) -> Dict[str, sitk.Image]:
    label_stats = sitk.LabelShapeStatisticsImageFilter()
    label_stats.Execute(mask)

    if 1 not in label_stats.GetLabels():
        logger.warning("No foreground label in mask — returning images uncropped")
        return images

    bbox = label_stats.GetBoundingBox(1)
    size = [bbox[3], bbox[4], bbox[5]]
    index = [bbox[0], bbox[1], bbox[2]]

    cropped: Dict[str, sitk.Image] = {}
    for name, img in images.items():
        cropped[name] = sitk.RegionOfInterest(img, size=size, index=index)

    first_key = next(iter(cropped))
    logger.info(
        f"Cropped images from {mask.GetSize()} to {cropped[first_key].GetSize()}"
    )
    return cropped


@dataclass
class RegressionPipeline:
    """Pair a CT with an existing or simulated CBCT on one grid."""

    simulator: Simulator = field(default_factory=Simulator)
    use_rigid: bool = True
    use_deformable: bool = False
    registration_config: RegistrationConfig | None = None

    def register_ct_to_cbct(
        self,
        ct_image: sitk.Image,
        cbct_image: sitk.Image,
        output_dir: Union[str, Path],
        fixed_mask: Optional[sitk.Image] = None,
        moving_mask: Optional[sitk.Image] = None,
    ) -> Tuple[sitk.Image, Optional[Path]]:
        if not (self.use_rigid or self.use_deformable):
            return sitk.Resample(
                ct_image, cbct_image, sitk.Transform(), sitk.sitkLinear, -1024
            ), None
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Fail fast if the deformable stage would later invoke Docker without the
        # required image available — users otherwise see a swallowed subprocess error.
        if self.use_deformable:
            assert_docker_prerequisites()

        reg_config = self.registration_config or RegistrationConfig()
        engine = RegistrationEngine(reg_config)

        try:
            registered_ct, transform_file = engine.register_ct_to_cbct(
                ct_image=ct_image,
                cbct_image=cbct_image,
                output_dir=output_dir,
                use_rigid=self.use_rigid,
                use_deformable=self.use_deformable,
                fixed_mask=fixed_mask,
                moving_mask=moving_mask,
            )
        finally:
            engine.cleanup_persistent_data_dir()

        logger.info("CT-to-CBCT registration complete")
        return registered_ct, transform_file

    def run(
        self, ct_image, output_dir, cbct_image=None, *, crop_to_fov=True, **options
    ):
        output_dir = Path(output_dir)
        if cbct_image is None:
            patient = (
                Patient.from_images(ct_image)
                if isinstance(ct_image, sitk.Image)
                else ct_image
            )
            result = self.simulator.run(patient, return_result=True, **options)
            target_cbct, fov_mask = result.cbct, result.fov_mask
            ct_image = patient.ct_image
        else:
            if options:
                raise ValueError("Simulation options require a simulated CBCT")
            target_cbct, fov_mask = cbct_image, _create_fov_mask(cbct_image)

        logger.info("Registering CT to CBCT")
        reg_output = output_dir / "registration"
        registered_ct, transform_path = self.register_ct_to_cbct(
            ct_image=ct_image,
            cbct_image=target_cbct,
            output_dir=reg_output,
        )

        if fov_mask is None:
            fov_mask = _create_fov_mask(target_cbct)

        if crop_to_fov:
            logger.info("Cropping to FOV bounding box")
            cropped = _crop_to_mask(
                {"cbct": target_cbct, "ct": registered_ct, "mask": fov_mask},
                fov_mask,
            )
            target_cbct = cropped["cbct"]
            registered_ct = cropped["ct"]
            fov_mask = cropped["mask"]

        return {
            "cbct_image": target_cbct,
            "registered_ct": registered_ct,
            "fov_mask": fov_mask,
            "transform_path": transform_path,
        }
