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

"""SimpleElastix rigid alignment and native ITKImpact dense registration."""

from __future__ import annotations

import logging
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import List, Optional, Tuple
import SimpleITK as sitk
import numpy as np
from .registration_config import RegistrationConfig
from . import impact

logger = logging.getLogger(__name__)


class RegistrationError(RuntimeError):
    """The requested registration backend is unavailable."""


class RegistrationEngine:
    def __init__(self, config: RegistrationConfig):
        self.config = config

    def _itk_field(self, fixed, moving):
        """Estimate a pull field on an isotropic grid and resample the HU image once."""
        cfg = self.config
        spacing = cfg.spacing_mm
        size = (
            np.ceil(
                (np.array(fixed.GetSize()) - 1) * fixed.GetSpacing() / spacing
            ).astype(int)
            + 1
        )
        with TemporaryDirectory(prefix="simcbct-impact-") as workdir:
            root = Path(workdir)
            for name, image in (("fixed", fixed), ("moving", moving)):
                sampled = sitk.Resample(
                    image,
                    size=size.tolist(),
                    outputSpacing=[spacing] * 3,
                    outputOrigin=fixed.GetOrigin(),
                    outputDirection=fixed.GetDirection(),
                    defaultPixelValue=-1024,
                    outputPixelType=sitk.sitkFloat32,
                )
                sitk.WriteImage(sampled, str(root / f"{name}.mha"))
            args = [
                root / "fixed.mha",
                root / "moving.mha",
                cfg.model_path,
                root / "field.mha",
                cfg.device,
                str(spacing),
                str(cfg.regularization),
            ]
            if cfg.impact_python:
                subprocess.run([cfg.impact_python, impact.__file__, *args], check=True)
            else:
                impact.register(*args)
            field = sitk.ReadImage(str(root / "field.mha"), sitk.sitkVectorFloat64)
        if not field.IsSameImageGeometryAs(sampled):
            raise RegistrationError("Incorrect ITKImpact displacement grid")
        return sitk.Resample(field, fixed)

    def deform(self, fixed, moving, output_dir):
        if self.config.elastix_parameters:
            from .elastix import estimate_field

            field = estimate_field(fixed, moving, self.config, output_dir)
        else:
            field = self._itk_field(fixed, moving)
        if (
            field.GetNumberOfComponentsPerPixel() != 3
            or not field.IsSameImageGeometryAs(fixed)
            or not np.isfinite(sitk.GetArrayViewFromImage(field)).all()
        ):
            raise RegistrationError("Invalid IMPACT displacement field")
        jacobian = sitk.DisplacementFieldJacobianDeterminant(field)
        folded = np.mean(sitk.GetArrayViewFromImage(jacobian) <= 0)
        if folded:
            logger.warning(
                "IMPACT field has %.4f%% nonpositive Jacobians on the fixed grid. Review the deformation before use.",
                100 * folded,
            )
        path = output_dir / "impact_displacement.mha"
        sitk.WriteImage(sitk.Cast(field, sitk.sitkVectorFloat32), str(path))
        warped = sitk.Resample(
            moving,
            fixed,
            sitk.DisplacementFieldTransform(field),
            sitk.sitkLinear,
            -1024,
            sitk.sitkFloat32,
        )
        return warped, path

    def _check_elastix_available(self):
        """Check if SimpleElastix is available.

        Raises:
            RegistrationError: If SimpleElastix is not available
        """
        try:
            # Test if elastix functions are available
            sitk.ElastixImageFilter()
        except AttributeError:
            raise RegistrationError(
                "SimpleElastix is required for image registration. "
                "If standard SimpleITK overwrote the shared module, run "
                "python -m pip install --no-deps --force-reinstall simpleitk-simpleelastix==2.5.0.dev49"
            )

    def get_rigid_parameter_map(self) -> sitk.ParameterMap:
        """Get rigid parameter map for elastix registration.

        Returns:
            SimpleITK parameter map for rigid registration
        """
        self._check_elastix_available()

        parameter_map = sitk.GetDefaultParameterMap("rigid")

        # Customize parameters for CT-CBCT registration based on working configuration
        parameter_map["AutomaticParameterEstimation"] = ["true"]
        parameter_map["AutomaticScalesEstimation"] = ["false"]
        parameter_map["AutomaticTransformInitialization"] = ["true"]
        parameter_map["AutomaticTransformInitializationMethod"] = ["CenterOfGravity"]
        parameter_map["CheckNumberOfSamples"] = ["true"]
        parameter_map["DefaultPixelValue"] = ["-1024.000000"]
        parameter_map["FinalBSplineInterpolationOrder"] = ["3"]
        parameter_map["FixedImagePyramid"] = ["FixedSmoothingImagePyramid"]
        parameter_map["ImageSampler"] = ["RandomCoordinate"]
        parameter_map["Interpolator"] = ["LinearInterpolator"]
        parameter_map["MaximumNumberOfIterations"] = ["256"]
        parameter_map["MaximumNumberOfSamplingAttempts"] = ["8"]
        parameter_map["Metric"] = ["AdvancedMattesMutualInformation"]
        parameter_map["MovingImagePyramid"] = ["MovingSmoothingImagePyramid"]
        parameter_map["NewSamplesEveryIteration"] = ["true"]
        parameter_map["NumberOfResolutions"] = ["4"]
        parameter_map["NumberOfSamplesForExactGradient"] = ["4096"]
        parameter_map["NumberOfSpatialSamples"] = ["2048"]
        parameter_map["Optimizer"] = ["AdaptiveStochasticGradientDescent"]
        parameter_map["Registration"] = ["MultiResolutionRegistration"]
        parameter_map["ResampleInterpolator"] = ["FinalBSplineInterpolator"]
        parameter_map["Resampler"] = ["DefaultResampler"]
        parameter_map["ResultImageFormat"] = ["nii"]
        parameter_map["Transform"] = ["EulerTransform"]
        parameter_map["WriteIterationInfo"] = ["false"]
        parameter_map["WriteResultImage"] = ["true"]

        return parameter_map

    def rigid_registration_elastix(
        self,
        fixed_image: sitk.Image,
        moving_image: sitk.Image,
        fixed_mask: Optional[sitk.Image] = None,
        moving_mask: Optional[sitk.Image] = None,
    ) -> Tuple[sitk.Image, List[sitk.ParameterMap]]:
        """Perform rigid registration using SimpleITK Elastix.

        Args:
            fixed_image: Fixed (reference) image
            moving_image: Moving image to align
            fixed_mask: Optional mask for fixed image
            moving_mask: Optional mask for moving image

        Returns:
            Tuple of (registered image, transform parameter maps)
        """
        self._check_elastix_available()

        logger.info("Performing rigid registration with SimpleITK Elastix...")

        # Initialize Elastix
        elastix = sitk.ElastixImageFilter()
        elastix.SetFixedImage(fixed_image)
        elastix.SetMovingImage(moving_image)

        # Set masks if provided
        if fixed_mask is not None:
            logger.info("Using fixed image mask for rigid registration")
            elastix.SetFixedMask(fixed_mask)
        if moving_mask is not None:
            logger.info("Using moving image mask for rigid registration")
            elastix.SetMovingMask(moving_mask)

        # Set rigid parameter map
        parameter_map = self.get_rigid_parameter_map()
        elastix.SetParameterMap(parameter_map)

        # Elastix writes intermediate images and transforms even for in-memory inputs.
        elastix.LogToConsoleOff()
        with TemporaryDirectory(prefix="simcbct-rigid-") as workdir:
            elastix.SetOutputDirectory(workdir)
            elastix.Execute()
            result_image = elastix.GetResultImage()
            transform_parameter_maps = elastix.GetTransformParameterMap()

        logger.info("Rigid registration completed successfully")

        return result_image, transform_parameter_maps

    def register_ct_to_cbct(
        self,
        ct_image: sitk.Image,
        cbct_image: sitk.Image,
        output_dir: Path,
        use_rigid: bool = True,
        use_deformable: bool = False,
        fixed_mask: Optional[sitk.Image] = None,
        moving_mask: Optional[sitk.Image] = None,
    ) -> Tuple[sitk.Image, Optional[Path]]:
        """Register CT to CBCT (CBCT as fixed, CT as moving).

        Uses SimpleElastix for rigid alignment and standalone elastix or ITKImpact for deformation.

        Args:
            ct_image: CT image to register
            cbct_image: CBCT image (reference)
            output_dir: Directory for output files
            use_rigid: Whether to perform rigid registration first
            use_deformable: Whether to perform deformable registration
            fixed_mask: Optional mask for CBCT (fixed) image
            moving_mask: Optional mask for CT (moving) image

        Returns:
            Tuple of (registered CT image, path to deformation transform or None)
        """
        if use_deformable:
            if not self.config.model_path or not self.config.model_path.is_file():
                raise RegistrationError(
                    "IMPACT requires a trusted TorchScript model file"
                )
            if self.config.impact_python is None and not self.config.elastix_parameters:
                import itk

                if not hasattr(itk, "ImpactCoarseRegistration"):
                    raise RegistrationError(
                        "Install itk-impact or select its interpreter with --impact-python"
                    )
        output_dir.mkdir(parents=True, exist_ok=True)
        transform_file = None

        # Save original images
        ct_path = output_dir / "ct_original.mha"
        cbct_path = output_dir / "cbct_original.mha"
        sitk.WriteImage(ct_image, str(ct_path))
        sitk.WriteImage(cbct_image, str(cbct_path))

        current_ct = ct_image

        # Rigid registration using SimpleITK Elastix
        if use_rigid:
            logger.info(
                "Performing rigid registration with Elastix (CBCT fixed, CT moving)"
            )
            rigid_ct, rigid_transform_maps = self.rigid_registration_elastix(
                fixed_image=cbct_image,
                moving_image=current_ct,
                fixed_mask=fixed_mask,
                moving_mask=moving_mask,
            )
            sitk.WriteImage(rigid_ct, str(output_dir / "ct_rigid.mha"))

            # Save rigid transform
            for i, param_map in enumerate(rigid_transform_maps):
                sitk.WriteParameterFile(
                    param_map, str(output_dir / f"RigidTransformParameters.{i}.txt")
                )

            current_ct = rigid_ct

        if use_deformable:
            current_ct, transform_file = self.deform(cbct_image, current_ct, output_dir)
            sitk.WriteImage(current_ct, str(output_dir / "ct_deformed.mha"))
        return current_ct, transform_file
