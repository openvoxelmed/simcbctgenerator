"""Organ agreement on the registered CT and measured CBCT before target editing."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
import SimpleITK as sitk

# HCedric/IMPACTSeg fine-3d app.json terminology, not TotalSegmentator IDs.
MOBILE = {
    "urinary_bladder": 57,
    "small_intestine": 54,
    "colon": 56,
    "prostate": 104,
    "seminal_vesicle": 105,
}
PELVIS = {
    **MOBILE,
    "femur_left": 64,
    "femur_right": 65,
    "hip_left": 66,
    "hip_right": 67,
    "sacrum": 68,
}


def impact_seg(image, executable="impact-seg-konfai"):
    """Run one fine-3D fold locally and return the multi-label image."""
    with TemporaryDirectory(prefix="simcbct-seg-") as tmp:
        root = Path(tmp)
        sitk.WriteImage(image, str(root / "image.mha"))
        subprocess.run(
            [
                executable,
                "segment",
                "fine-3d",
                "-i",
                root / "image.mha",
                "-o",
                root / "pred",
                "--gpu",
                "0",
                "--ensemble",
                "1",
            ],
            check=True,
        )
        outputs = list((root / "pred").rglob("Output.mha"))
        if len(outputs) != 1:
            raise RuntimeError(
                f"Expected one IMPACT-Seg label volume, found {len(outputs)}"
            )
        labels = sitk.ReadImage(str(outputs[0]))
    if not labels.IsSameImageGeometryAs(image):
        raise ValueError("IMPACT-Seg output does not match the input grid")
    return labels


def organ_agreement(ct_labels, cbct_labels, fov, organs=None):
    """Report each organ separately. A missing label never counts as agreement."""
    for image in (ct_labels, cbct_labels):
        if not image.IsSameImageGeometryAs(fov):
            raise ValueError("Organ labels must be on the fixed CBCT grid")
    valid = sitk.GetArrayViewFromImage(fov) > 0
    a, b = map(sitk.GetArrayViewFromImage, (ct_labels, cbct_labels))
    spacing = np.array(fov.GetSpacing()[::-1])
    voxel_ml = float(spacing.prod() / 1000)
    metrics = {}
    for name, label in (PELVIS if organs is None else organs).items():
        x, y = (a == label) & valid, (b == label) & valid
        nx, ny = int(x.sum()), int(y.sum())
        row = dict(
            ct_ml=nx * voxel_ml, cbct_ml=ny * voxel_ml, dice=None, centroid_mm=None
        )
        if nx and ny:
            row["dice"] = 2 * int((x & y).sum()) / (nx + ny)
            delta = np.argwhere(x).mean(0) - np.argwhere(y).mean(0)
            row["centroid_mm"] = float(np.linalg.norm(delta * spacing))
        else:
            row["missing"] = [k for k, n in (("ct", nx), ("cbct", ny)) if not n]
        metrics[name] = row
    return metrics
