"""A small synthetic case for exercising the pipelines without patient data."""

from pathlib import Path
import numpy as np
import SimpleITK as sitk
from simcbctgenerator import scanner_config


def case():
    z, y, x = np.ogrid[-24:24, -24:24, -24:24]
    radius = x * x + y * y
    body = (radius < 18**2) & (abs(z) < 22)
    labels = ((x + 7) ** 2 + y * y + z * z < 5**2).astype(np.uint8)
    labels[(x - 7) ** 2 + y * y + z * z < 5**2] = 2
    ct = np.where(body, 80.0 * labels, -1000.0)
    phantom = np.where(
        (radius < 22**2) & (abs(z) < 23), 1000 + 5 * np.sin(radius / 12), 0
    )
    images = [
        sitk.GetImageFromArray(a)
        for a in (ct.astype(np.float32), labels, phantom.astype(np.float32))
    ]
    for image in images:
        image.SetSpacing([4.0] * 3)
        image.SetOrigin([-94.0] * 3)
    return images


def protocol():
    return (
        scanner_config("elekta_xvi", "balanced")
        .with_geometry(
            detector_pixels_w=96,
            detector_pixels_h=96,
            angle_increments=15.0,
            detector_offset=0.0,
        )
        .with_physics(photon_flux=4.16e5, scatter_photons=128, scatter_orders=2)
        .with_reconstruction_volume(
            recon_size=[48] * 3, recon_spacing=[4.0] * 3, recon_origin=[-94.0] * 3
        )
    )


def write_case(folder=Path("output/demo")):
    folder.mkdir(exist_ok=True, parents=True)
    for name, image in zip(("ct", "labels", "phantom"), case()):
        sitk.WriteImage(image, str(folder / f"{name}.mha"))
    (folder / "scan.yaml").write_text(protocol().to_yaml())
    return folder


if __name__ == "__main__":
    write_case()
