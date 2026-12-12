"""Shared, slice-wise contrast suppression for masked CT voxels."""

import SimpleITK as sitk
import torch
from torch.nn.functional import conv2d


@torch.no_grad()
def correct_contrast(ct: sitk.Image, mask: sitk.Image, *, device="cuda") -> sitk.Image:
    if mask.GetSize() != ct.GetSize():
        mask = sitk.Resample(mask, ct, sitk.Transform(), sitk.sitkNearestNeighbor)
    hu = torch.as_tensor(sitk.GetArrayFromImage(ct), device=device, dtype=torch.float32)
    region = torch.as_tensor(sitk.GetArrayFromImage(mask), device=device).bool() & (
        hu > 50
    )
    # Match the original Gaussian with sigma=1 pixel, radius=4 and zero padding.
    axis = torch.arange(-4, 5, device=device, dtype=hu.dtype)
    weights = torch.exp(-0.5 * axis.square())
    weights /= weights.sum()
    kernel = torch.outer(weights, weights)[None, None]
    blurred = conv2d(region[:, None].float(), kernel, padding=4)[:, 0]
    noise = 1 + 0.02 * torch.randn_like(hu)
    result = sitk.GetImageFromArray((hu - blurred * hu * noise * 0.92).cpu().numpy())
    result.CopyInformation(ct)
    return result
