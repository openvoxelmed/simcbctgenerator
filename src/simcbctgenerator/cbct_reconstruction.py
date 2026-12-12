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

"""Module for CBCT reconstruction using RTK FDK algorithm."""

import itk
from itk import RTK as rtk
import SimpleITK as sitk
import numpy as np
import logging
from simcbctgenerator.utils import log_time
from simcbctgenerator.utils.config import CBCTSystemConfig
from simcbctgenerator.utils.physics_config import attenuation_scale

logger = logging.getLogger(__name__)

UINT16_MAX = 65535




class SyntheticCBCTReconstruction:
    """CBCT reconstruction using RTK FDK algorithm."""
    def __init__(self, system_config: CBCTSystemConfig, gpu: bool = False):
        self.system_config: CBCTSystemConfig = system_config
        self.gpu: bool = gpu

        self.CPUImageType = rtk.Image[itk.F,3]
        self.GPUImageType = rtk.CudaImage[itk.F,3]

        self.geometry = None
        self.fov_img = None

        self._init()
        self.build_graph(gpu=gpu)

        self.build_fov()


    def _init(self):
        if self.system_config.effective_angles is not None:
            self.construct_geometry(self.system_config.effective_angles)

    def build_fov(self):
        source = rtk.ConstantImageSource[self.CPUImageType].New()
        source.SetSpacing(self.system_config.recon_spacing)
        source.SetOrigin(self.system_config.recon_origin)
        source.SetSize(self.system_config.recon_size)
        source.SetConstant(1)
        source.Update()

        projection = rtk.ConstantImageSource[self.CPUImageType].New()
        projection.SetSpacing((self.system_config.pixel_size[0], self.system_config.pixel_size[1], 1))
        projection.SetSize((self.system_config.detector_pixels_w,
                            self.system_config.detector_pixels_h,
                            len(self.system_config.effective_angles)))
        projection.SetOrigin((-(self.system_config.detector_pixels_w-1) / 2 * self.system_config.pixel_size[0],
                      -(self.system_config.detector_pixels_h-1) / 2 * self.system_config.pixel_size[1],
                      0.0))
        projection.SetConstant(1)

        FOVFilterType = rtk.FieldOfViewImageFilter[self.CPUImageType, self.CPUImageType]
        fieldofview = FOVFilterType.New()
        fieldofview.SetInput(0, source.GetOutput())
        fieldofview.SetProjectionsStack(projection.GetOutput())
        fieldofview.SetMask(True)
        fieldofview.SetDisplacedDetector(True)
        fieldofview.SetGeometry(self.geometry)
        fieldofview.Update()

        fov = fieldofview.GetOutput()

        fov_sitk = self.itk_to_sitk(fov)

        self.fov_img = sitk.Cast(fov_sitk, sitk.sitkUInt8)

    def construct_geometry(self, angles):
        """Construct RTK geometry from gantry angles.

        Args:
            angles: Gantry angles in degrees (0-360 convention)

        The scanner convention is shared with the DRR projector.
        """
        logger.info("construct geometry")

        # Normalize all angles to [0, 360) range
        # angles = np.asarray(angles) % 360

        self.geometry = rtk.ThreeDCircularProjectionGeometry.New()

        # Get geometry data for per-angle offsets
        geo_data = self.system_config.geometry_data

        for i, angle in enumerate(angles):
            # Get per-angle offsets using the original angle (for XML geometry matching)
            if self.system_config.has_xml_geometry:
                # Use angle-based lookup for XML geometry
                offset_x, offset_y = geo_data.get_offsets_at_angle(angle)
            else:
                # Use index-based lookup for config-based geometry
                if i < geo_data.num_projections:
                    offset_x, offset_y = geo_data.get_offsets_at_index(i)
                else:
                    offset_x, offset_y = geo_data.get_offsets_at_index(geo_data.num_projections - 1)

            # Use effective distances (from XML if available, else config)
            # Convert to native Python floats for RTK compatibility
            # XML offsets are already in RTK convention, config offsets need negation
            if self.system_config.has_xml_geometry:
                proj_offset_x = float(offset_x)
                proj_offset_y = float(offset_y)
            else:
                proj_offset_x = float(-offset_x)
                proj_offset_y = float(-offset_y)

            physical_angle = self.system_config.gantry_angle(angle) % 360

            self.geometry.AddProjection(
                float(self.system_config.effective_source_origin_distance),
                float(self.system_config.effective_source_detector_distance),
                float(physical_angle),
                proj_offset_x,
                proj_offset_y,
                0.0,             # in-plane angle
                0.0              # out-of-plane angle
            )

        self.geometry.Update()

    def correct_and_crop(self, recon: sitk.Image):
        # Invert the projector's HU -> attenuation conversion, so water reads 0 HU.
        recon = sitk.Multiply(recon, attenuation_scale(self.system_config))
        recon = sitk.Add(recon, -1000.0)
        recon = sitk.Clamp(recon, lowerBound=-1000.0, upperBound=3071.0, outputPixelType=sitk.sitkFloat32)
        recon = sitk.Cast(recon, sitk.sitkInt16)
        if self.fov_img:
            return sitk.Mask(recon, self.fov_img, -1024)
        return recon

    def build_graph(self, gpu=False):

        logger.info("Start building graph")

        ImageType = rtk.Image[itk.F,3]
        if self.gpu:
            ImageType = rtk.CudaImage[itk.F,3]

            self.offsetFilter = rtk.CudaDisplacedDetectorImageFilter.New()
            self.offsetFilter.SetGeometry(self.geometry)
            self.parkerFilter = rtk.CudaParkerShortScanImageFilter.New()
        else:
            self.offsetFilter = rtk.DisplacedDetectorImageFilter[ImageType].New()
            self.offsetFilter.SetGeometry(self.geometry)
            self.parkerFilter = rtk.ParkerShortScanImageFilter[ImageType].New()

        self.parkerFilter.SetInput(self.offsetFilter.GetOutput())
        self.parkerFilter.SetGeometry(self.geometry)
        self.parkerFilter.InPlaceOff()
        self.parkerFilter.SetAngularGapThreshold(20 * 3.14159265359 / 180.0)

        self.constantImageSource = rtk.ConstantImageSource[ImageType].New()
        self.constantImageSource.SetOrigin( self.system_config.recon_origin )
        self.constantImageSource.SetSpacing( self.system_config.recon_spacing )
        self.constantImageSource.SetSize( self.system_config.recon_size )
        self.constantImageSource.SetConstant(0.)
        # FDK reconstruction
        FDKType = rtk.FDKConeBeamReconstructionFilter
        if gpu:
            FDKType = rtk.CudaFDKConeBeamReconstructionFilter
        self.feldkamp = FDKType.New()
        self.feldkamp.SetInput(0, self.constantImageSource.GetOutput())
        self.feldkamp.SetInput(1, self.parkerFilter.GetOutput())
        self.feldkamp.SetGeometry(self.geometry)
        # Vendor-specific ramp filter settings (matched to COBRA preprocessing):
        #   Varian OBI:  Hann 0.5 / 0.5  (aggressive smoothing, high noise raw data)
        #   Elekta XVI:  Hann 0.99 / 0.0 (near-Ram-Lak in x, no Y smoothing)
        is_varian = self.system_config.vendor == "varian"
        if is_varian:
            self.feldkamp.GetRampFilter().SetTruncationCorrection(0.5)
            self.feldkamp.GetRampFilter().SetHannCutFrequency(0.5)
            self.feldkamp.GetRampFilter().SetHannCutFrequencyY(0.5)
        else:
            self.feldkamp.GetRampFilter().SetTruncationCorrection(0.2)
            self.feldkamp.GetRampFilter().SetHannCutFrequency(0.99)
            self.feldkamp.GetRampFilter().SetHannCutFrequencyY(0.0)
        self.feldkamp.SetProjectionSubsetSize(64)


    @log_time(logger)
    def fdk(self, proj):
        logger.info("Reconstruction started.")
        self.offsetFilter.SetInput(proj)
        self.feldkamp.Update()
        if self.gpu:
            fdk = rtk.Image[itk.F,3].New()
            fdk.SetPixelContainer(self.feldkamp.GetOutput().GetPixelContainer())
            fdk.CopyInformation(self.feldkamp.GetOutput())
            fdk.SetBufferedRegion(self.feldkamp.GetOutput().GetBufferedRegion())
            fdk.SetRequestedRegion(self.feldkamp.GetOutput().GetRequestedRegion())
            return fdk
        return self.feldkamp.GetOutput()

    def reconstruct_array(self, line_integrals: np.ndarray) -> sitk.Image:
        """Reconstruct negative log transmissions (views, rows, columns)."""
        c = self.system_config
        expected = (len(c.effective_angles), c.detector_pixels_h, c.detector_pixels_w)
        if line_integrals.shape != expected:
            raise ValueError(f"Expected {expected} line integrals, got {line_integrals.shape}")
        data = np.ascontiguousarray(line_integrals, dtype=np.float32)
        image = itk.image_view_from_array(data)
        dx, dy = c.pixel_size
        image.SetSpacing((dx, dy, 1.0))
        image.SetOrigin((-(expected[2]-1)*dx/2, -(expected[1]-1)*dy/2, 0.0))
        projections = image
        if self.gpu:
            projections = self.GPUImageType.New()
            projections.SetPixelContainer(image.GetPixelContainer())
            projections.CopyInformation(image)
            projections.SetBufferedRegion(image.GetBufferedRegion())
            projections.SetRequestedRegion(image.GetRequestedRegion())
        return self.correct_and_crop(self.itk_to_sitk(self.fdk(projections)))

    def itk_to_sitk(self, img):
        sitk_img = sitk.GetImageFromArray(itk.array_from_image(img))

        # RTK's frame maps to LPS by this rotation. Placing the RTK grid with it and letting
        # DICOMOrient flip the axes keeps every voxel at its true LPS position; the flipped
        # axes then start at -(origin + (size - 1) * spacing), not at the RTK origin.
        direction = np.array([[0.0, 0.0, -1.0],
                              [-1.0, 0.0, 0.0],
                              [0.0, -1.0, 0.0]])
        sitk_img.SetSpacing([float(s) for s in img.GetSpacing()])
        sitk_img.SetOrigin((direction @ np.array(img.GetOrigin(), dtype=np.float64)).tolist())
        sitk_img.SetDirection(direction.flatten().tolist())

        sitk_img_corrected = sitk.DICOMOrient(sitk_img)

        return sitk_img_corrected
