"""Generate aligned CT, CBCT and segmentation labels."""

from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import SimpleITK as sitk

from ..patient import Patient
from ..simulator import Simulator
from .phantom import PhantomPipeline


@dataclass
class SegmentationPipeline:
    """Label IDs follow organ order by default. Larger IDs win overlaps."""

    organ_list: list[str]
    priority: list[int] | None = None
    simulator: Simulator | PhantomPipeline = field(default_factory=Simulator)
    use_totalsegmentator: bool = True

    def run(
        self,
        ct_image=None,
        *,
        patient=None,
        mask_image=None,
        output_dir=None,
        **options,
    ):
        if (patient is None) == (ct_image is None):
            raise ValueError("Supply one CT image or patient")
        names = [name.lower() for name in self.organ_list]
        labels = (
            list(range(1, len(names) + 1)) if self.priority is None else self.priority
        )
        if (
            not names
            or len(set(names)) != len(names)
            or len(labels) != len(names)
            or len(set(labels)) != len(names)
            or not all(isinstance(i, int) and 1 <= i <= 255 for i in labels)
        ):
            raise ValueError(
                "Provide unique organ names and one unique label from 1 to 255 per organ"
            )
        if patient is None:
            patient = Patient.from_images(ct_image)
        else:
            patient = copy(patient)
            patient.dicom_reader = copy(patient.dicom_reader)
        ct = patient.ct_image
        available = {
            name.lower(): mask for name, mask in patient.mask_dictionary.items()
        }
        if mask_image is not None:
            present = set(np.unique(sitk.GetArrayViewFromImage(mask_image)))
            available.update(
                {
                    name: mask_image == label
                    for name, label in zip(names, labels)
                    if label in present
                }
            )
        missing = [name for name in names if name not in available]
        auto_segment = options.pop("auto_segment", None)
        patient.auto_segment = self.use_totalsegmentator and (
            getattr(patient, "auto_segment", True)
            if auto_segment is None
            else auto_segment
        )
        if missing:
            if not patient.auto_segment:
                raise ValueError(f"Missing segmentation masks: {', '.join(missing)}")
            from ..organ_mask_generator import OrganMaskGenerator

            available.update(
                OrganMaskGenerator(
                    fast_mode=True, device="gpu"
                ).generate_multi_organ_masks(ct, missing)
            )
        masks = {}
        for name in names:
            mask = sitk.Image(available[name])
            if np.allclose(
                mask.GetOrigin(), patient.original_origin, rtol=0, atol=1e-5
            ):
                mask.SetOrigin(ct.GetOrigin())
            if not mask.IsSameImageGeometryAs(ct):
                raise ValueError(f"{name} must share the CT grid")
            masks[name] = mask != 0
        patient.dicom_reader.mask_dictionary = available | masks
        result = self.simulator.run(patient, return_result=True, **options)
        image, fov = result.cbct, result.fov_mask
        combined = sitk.Image(image.GetSize(), sitk.sitkUInt8)
        combined.CopyInformation(image)
        for label, name in zip(labels, names):
            aligned = sitk.Resample(
                masks[name], image, sitk.Transform(), sitk.sitkNearestNeighbor
            )
            combined = sitk.Maximum(combined, aligned * label)
        resampled = sitk.Resample(ct, image, sitk.Transform(), sitk.sitkLinear, -1024)
        if fov is not None:
            combined = sitk.Mask(combined, fov)
            resampled = sitk.Mask(resampled, fov, -1024)
        outputs = dict(
            simulated_cbct=image,
            label_mask=combined,
            resampled_ct=resampled,
            fov_mask=fov,
            organ_masks=masks,
        )
        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            for key, value in outputs.items():
                if isinstance(value, sitk.Image):
                    sitk.WriteImage(value, str(Path(output_dir) / f"{key}.mha"))
        return outputs
