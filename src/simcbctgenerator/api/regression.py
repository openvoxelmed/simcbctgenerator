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

        engine = RegistrationEngine(self.registration_config or RegistrationConfig())
        return engine.register_ct_to_cbct(
            ct_image,
            cbct_image,
            output_dir,
            use_rigid=self.use_rigid,
            use_deformable=self.use_deformable,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
        )

    def run(
        self,
        ct_image,
        output_dir,
        cbct_image=None,
        *,
        crop_to_fov=True,
        cbct_background=None,
        xvi_transform: sitk.Transform | None = None,
        air_source_hu=None,
        pelvis_sct=False,
        body_mask=None,
        lung_mask=None,
        report=False,
        impact_seg_executable=None,
        ct_labels=None,
        cbct_labels=None,
        organs=None,
        **options,
    ):
        """Register first, measure organ agreement on unedited volumes, then optionally build a virtual CT.

        For uncorrected XVI images, pass the recorded transform returned by
        get_sitk_image_from_xvi(..., apply_correction=False, return_transform=True).
        The inverse maps CBCT samples into the CT before any further alignment.
        Set cbct_background to exclude known exterior padding from rigid alignment
        and evaluation. Enclosed voxels of the same value stay in the field of view.
        All auxiliary images must share the full fixed grid. Supply a corrected HU
        image for COBRA blending. Explicit label maps override IMPACT-Seg per input.
        Set report=True for an HTML overlay report and per-organ scores. A rigid
        baseline is scored when the pipeline runs both registration stages.
        The returned registered_ct always preserves the original registration.
        """
        if report:
            impact_seg_executable = impact_seg_executable or "impact-seg-konfai"
        if pelvis_sct and air_source_hu is not None:
            raise ValueError("Choose either pelvis_sct or air_source_hu")
        if (
            not pelvis_sct
            and air_source_hu is None
            and (body_mask is not None or lung_mask is not None)
        ):
            raise ValueError("Body and lung masks require air_source_hu or pelvis_sct")
        if organs is not None and not (
            impact_seg_executable or (ct_labels is not None and cbct_labels is not None)
        ):
            raise ValueError("Organ evaluation requires both label maps or IMPACT-Seg")
        output_dir = Path(output_dir)
        if xvi_transform is not None:
            if cbct_image is None:
                raise ValueError("xvi_transform requires an uncorrected measured CBCT")
            ct_image = sitk.Resample(
                ct_image, cbct_image, xvi_transform.GetInverse(), sitk.sitkLinear, -1024
            )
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
            target_cbct = cbct_image
            # Measured data may use a scanner-specific padding value outside the FOV.
            fov_mask = (
                _create_fov_mask(cbct_image)
                if cbct_background is None
                else sitk.BinaryFillhole(cbct_image != cbct_background)
            )

        logger.info("Registering CT to CBCT")
        reg_output = output_dir / "registration"
        registered_ct, transform_path = self.register_ct_to_cbct(
            ct_image=ct_image,
            cbct_image=target_cbct,
            fixed_mask=fov_mask
            if cbct_image is not None and cbct_background is not None
            else None,
            output_dir=reg_output,
        )

        if fov_mask is None:
            fov_mask = _create_fov_mask(target_cbct)

        images = dict(
            cbct_image=target_cbct, registered_ct=registered_ct, fov_mask=fov_mask
        )
        result = {"transform_path": transform_path}
        if pelvis_sct:
            from ..registration.pelvis import pelvis_sct as predict_pelvis

            air_source_hu = predict_pelvis(target_cbct)
            images["pelvis_sct"] = air_source_hu
        if impact_seg_executable or ct_labels is not None or cbct_labels is not None:
            from ..registration.evaluation import impact_seg, organ_agreement

            if (ct_labels is None or cbct_labels is None) and not impact_seg_executable:
                raise ValueError(
                    "Provide both sets of organ labels or an IMPACT-Seg executable"
                )
            if ct_labels is None:
                ct_labels = impact_seg(registered_ct, impact_seg_executable)
            if cbct_labels is None:
                cbct_labels = impact_seg(target_cbct, impact_seg_executable)
            result["organ_metrics"] = organ_agreement(
                ct_labels, cbct_labels, fov_mask, organs
            )
            images.update(ct_labels=ct_labels, cbct_labels=cbct_labels)
            if air_source_hu is not None and lung_mask is None and organs is None:
                lung_mask = ((ct_labels >= 13) & (ct_labels <= 17)) | (
                    (cbct_labels >= 13) & (cbct_labels <= 17)
                )
        if air_source_hu is not None:
            from ..registration.cavities import copy_air_cavities

            images.update(
                copy_air_cavities(
                    registered_ct,
                    air_source_hu,
                    fov_mask,
                    body_mask=body_mask,
                    lung_mask=lung_mask,
                )
            )
        if report:
            from ..registration.report import write_report

            baseline = None
            rigid = None
            if self.use_rigid and self.use_deformable:
                rigid = sitk.ReadImage(str(reg_output / "ct_rigid.mha"))
                baseline = organ_agreement(
                    impact_seg(rigid, impact_seg_executable),
                    cbct_labels,
                    fov_mask,
                    organs,
                )
                result["rigid_metrics"] = baseline
            result["report_path"] = write_report(
                output_dir,
                images,
                result["organ_metrics"],
                baseline=baseline,
                rigid_ct=rigid,
                organs=organs,
            )
        if crop_to_fov:
            images = _crop_to_mask(images, fov_mask)
        return result | images
