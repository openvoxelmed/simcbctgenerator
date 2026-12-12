"""Generate an HU source with the optional local COBRA preprocessing checkout."""

import argparse
from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk

from case_data import folder, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "preprocessing", type=Path, help="Trusted COBRA preprocessing checkout"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = args.preprocessing.resolve()
    sys.path.insert(0, str(root / "utils"))
    from sct_generator import StandaloneRegressionInference

    measured = read("cbct.nii.gz")
    model = StandaloneRegressionInference(
        root / "configs/checkpoint", device=args.device
    )
    hu = model.predict(
        sitk.GetArrayFromImage(measured).astype(np.float32),
        apply_normalization=True,
        apply_denormalization=True,
    )
    image = sitk.GetImageFromArray(hu.squeeze())
    image.CopyInformation(measured)
    sitk.WriteImage(image, str(folder("qc") / "cobra_sct.mha"))


if __name__ == "__main__":
    main()
