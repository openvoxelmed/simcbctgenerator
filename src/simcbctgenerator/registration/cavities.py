"""COBRA virtual CT mismatch blending on the registered CT grid."""

import numpy as np
import SimpleITK as sitk


def _outline(image):
    # Axial hole filling keeps internal gas while excluding connected exterior air.
    tissue = (
        sitk.RelabelComponent(
            sitk.ConnectedComponent(image > -300), sortByObjectSize=True
        )
        == 1
    )
    slices = [sitk.BinaryFillhole(tissue[:, :, i]) for i in range(image.GetDepth())]
    body = sitk.JoinSeries(slices)
    body.CopyInformation(image)
    return body


def _air(image, body, radius):
    interior = sitk.BinaryErode(body, [radius, radius, 0], boundaryToForeground=False)
    threshold = int(np.ceil(20 / np.prod(image.GetSpacing())))
    components = sitk.ConnectedComponent((image < -250) & interior)
    return sitk.RelabelComponent(components, minimumObjectSize=threshold) > 0


def copy_air_cavities(
    registered_ct, source_hu, fov, *, body_mask=None, lung_mask=None, margin_mm=3.0
):
    """Blend an HU-calibrated CBCT or corrected sCT into mismatched internal air regions.

    Adapted from COBRA preprocessing VirtualCTCreator. Supply a lung mask for
    thoracic anatomy. All images must be in the fixed CBCT frame.
    """
    for image in (source_hu, fov, body_mask, lung_mask):
        if image is not None and not image.IsSameImageGeometryAs(registered_ct):
            raise ValueError("Air-copy inputs must share the fixed CBCT grid")
    if margin_mm <= 0 or not np.isfinite(margin_mm):
        raise ValueError("Air blend margin must be positive")
    src = sitk.Cast(source_hu, sitk.sitkFloat32)
    ct = sitk.Cast(registered_ct, sitk.sitkFloat32)
    valid = fov != 0
    values = sitk.GetArrayViewFromImage(src)[sitk.GetArrayViewFromImage(valid) > 0]
    if not values.size or not np.isfinite(values).all() or values.min() >= 0:
        raise ValueError(
            "Supply a finite HU-calibrated CBCT or corrected sCT, not raw detector intensities"
        )
    body = _outline(ct) if body_mask is None else body_mask != 0
    src_body = _outline(sitk.Mask(src, valid, -1024))
    region = body & src_body & valid
    if lung_mask is not None:
        region = region & (lung_mask == 0)
    ct_air = _air(ct, body, 2) & region
    cbct_air = _air(src, src_body, 3) & region
    mismatch = ct_air != cbct_air
    radii = [int(margin_mm / s) for s in ct.GetSpacing()]
    support = sitk.BinaryDilate(mismatch, radii) & region
    weight = sitk.DiscreteGaussian(
        sitk.Cast(support, sitk.sitkFloat32), variance=(margin_mm / 2) ** 2
    )
    weight = sitk.Mask(weight, support)
    blended = (1 - weight) * ct + weight * sitk.Clamp(src, upperBound=100.0)
    virtual = sitk.Mask(ct, support, maskingValue=1) + sitk.Mask(
        sitk.Clamp(blended, upperBound=100.0), support
    )
    return dict(virtual_ct=virtual, ct_air=ct_air, cbct_air=cbct_air, air_weight=weight)
