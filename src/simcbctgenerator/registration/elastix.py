"""Standalone elastix IMPACT plugin, independent of the Python ITK wheel."""

import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import SimpleITK as sitk


def estimate_field(fixed, moving, config, output_dir):
    """Run a supplied IMPACT B-spline parameter map and export the fixed-to-moving field."""
    params = config.elastix_parameters.read_text()
    if not re.search(r'(?m)^\s*\(Metric\s+"Impact"\s*\)', params):
        raise ValueError('Expected (Metric "Impact") in elastix parameter file')
    model = str(config.model_path.resolve())
    if '"' in model or "\n" in model:
        raise ValueError("Invalid elastix model path")
    params, count = re.subn(
        r'(?m)^\s*\(ImpactModelsPath(\d+)\s+"[^"]*"\s*\)',
        lambda m: f'(ImpactModelsPath{m[1]} "{model}")',
        params,
    )
    if not count or "(ImpactModelsPath0 " not in params:
        raise ValueError("Missing ImpactModelsPath0 in elastix parameter file")
    env = os.environ.copy()
    if config.libtorch_dir:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(
                None, [str(config.libtorch_dir.resolve()), env.get("LD_LIBRARY_PATH")]
            )
        )
    bin_dir = config.elastix_bin
    with TemporaryDirectory(prefix="simcbct-elastix-") as workdir:
        root = Path(workdir)
        sitk.WriteImage(fixed, str(root / "fixed.mha"))
        sitk.WriteImage(moving, str(root / "moving.mha"))
        (root / "params.txt").write_text(params)
        with (output_dir / "impact_elastix.log").open("w") as log:
            for name, args in [
                (
                    "elastix",
                    ["-f", "fixed.mha", "-m", "moving.mha", "-p", "params.txt"],
                ),
                ("transformix", ["-def", "all", "-tp", "TransformParameters.0.txt"]),
            ]:
                exe = bin_dir.resolve() / name if bin_dir else name
                subprocess.run(
                    [exe, *args, "-out", "."],
                    cwd=root,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        fields = [
            f
            for f in root.glob("deformationField.*")
            if f.name.endswith((".mhd", ".mha", ".nii", ".nii.gz"))
        ]
        if len(fields) != 1:
            raise RuntimeError(
                "Expected one transformix deformation field. Check impact_elastix.log"
            )
        return sitk.ReadImage(str(fields[0]), sitk.sitkVectorFloat64)
