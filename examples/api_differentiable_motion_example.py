"""Fit a deformed real thorax CT back to its reference using autograd.

Run from the project root:
    uv run --extra motion python examples/api_differentiable_motion_example.py

Uses test/test_data/thorax/ct.mha and mask.mha (labels 1=heart, 2=aorta,
3=lung, 4=spine), as in the existing thorax workflow. CUDA is required for
one-time legacy direction propagation. The PyTorch model can run on CPU or
CUDA. A known deformation creates the moving CT; fitting uses image intensities
only, and exports the moving CT resampled back into reference space.
"""

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))

import SimpleITK as sitk
import torch

from simcbctgenerator.motion.differentiable import (
    DifferentiableThoraxAbdomenMotion,
    MotionModelInitialValues,
    preprocess_fixed_geometry,
    warp_volume,
)


def load_images(
    ct_path: Path, labels_path: Path, spacing_mm: float
) -> tuple[sitk.Image, dict[str, sitk.Image]]:
    """Load real images and resample onto a smaller physical grid."""
    ct = sitk.ReadImage(str(ct_path), sitk.sitkFloat32)
    labels = sitk.ReadImage(str(labels_path))
    if ct.GetDimension() != 3 or labels.GetDimension() != 3:
        raise ValueError("CT and labels must be 3D images")
    # Preserve the first voxel's physical position and cover the input extent.
    size = [
        max(2, round((n - 1) * s / spacing_mm) + 1)
        for n, s in zip(ct.GetSize(), ct.GetSpacing(), strict=True)
    ]
    ct = sitk.Resample(
        ct,
        size,
        sitk.Transform(),
        sitk.sitkLinear,
        ct.GetOrigin(),
        (spacing_mm,) * 3,
        ct.GetDirection(),
        -1000.0,
        sitk.sitkFloat32,
    )
    labels = sitk.Resample(
        labels, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
    )
    masks = {
        name: labels == label
        for label, name in enumerate(("heart", "aorta", "lung", "spine"), start=1)
    }
    for name, mask in masks.items():
        if not sitk.GetArrayViewFromImage(mask).any():
            raise ValueError(f"Missing {name} label after resampling: {labels_path}")
    return ct, masks


def prepare_model(
    ct: sitk.Image, masks: dict[str, sitk.Image], device: str
) -> DifferentiableThoraxAbdomenMotion:
    """Propagate patient-specific direction bases once, outside autograd."""
    from simcbctgenerator.motion.motion_deformation_model_thorax import (
        MotionDeformationModelThorax,
    )
    from simcbctgenerator.utils.config import MotionConfig

    initial = MotionModelInitialValues()
    legacy = MotionDeformationModelThorax(
        MotionDeformationModelThorax.ParamsMotionDeformation(),
        MotionConfig(
            motion_type=MotionConfig.MotionType.THORAX,
            amplitude_breathing=initial.si_amplitude_mm,
            amplitude_heart=initial.heart_amplitude_mm,
            frequency_breathing=20,
            time_per_projection=0.18,
            uncertainty=0.0,
        ),
    )
    legacy.computeMotionDeformation(
        ct, masks, initial.si_amplitude_mm, initial.heart_amplitude_mm
    )
    direction = torch.tensor(ct.GetDirection(), dtype=torch.float32).reshape(3, 3)

    # These particular legacy attributes contain propagated, normalized image-
    # axis directions (plus the lung trend), not amplitude-scaled voxel fields.
    # Rotate them into LPS to initialize the new model's dimensionless bases.
    # This initializes a new model; it does not reproduce legacy phase fields.
    lung_basis = torch.from_numpy(legacy.displacement_field_lung).float() @ direction.T
    heart_basis = (
        torch.from_numpy(legacy.displacement_field_heart).float() @ direction.T
    )
    geometry = preprocess_fixed_geometry(
        ct, masks, lung_basis=lung_basis, heart_basis=heart_basis
    )
    return DifferentiableThoraxAbdomenMotion(
        geometry, initial=initial, reference_phase=0.5, enable_abdomen=False
    ).to(device)


def save_image(tensor: torch.Tensor, reference: sitk.Image, path: Path) -> None:
    image = sitk.GetImageFromArray(
        tensor.detach().cpu().numpy(), isVector=tensor.ndim == 4
    )
    image.CopyInformation(reference)
    sitk.WriteImage(image, str(path), useCompression=True)


def fit_ct_pair(
    model: DifferentiableThoraxAbdomenMotion,
    reference: torch.Tensor,
    moving: torch.Tensor,
    phase: float,
    mask: torch.Tensor,
    *,
    steps: int,
    learning_rate: float,
) -> list[dict[str, float]]:
    """Fit LR/AP/SI amplitudes using CT intensities, without target fields.

    The model's forward map goes from reference x to moving y=x+u(x).
    Therefore pulling the moving CT with u samples it in reference space.
    Timing and spatial parameters stay fixed to make this single-pair demo
    identifiable. More phases are needed to constrain temporal parameters.
    """
    names = ("raw_lr_amplitude", "raw_ap_amplitude", "raw_si_amplitude")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in names)
    optimizer = torch.optim.Adam(
        [getattr(model, name) for name in names], lr=learning_rate
    )
    history = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        field = model(phase)
        registered = warp_volume(moving, field, model.spacing_xyz, model.direction_lps)
        # Scaling HU keeps the loss numerically moderate; the foreground mask
        # prevents unchanged air from dominating the reported alignment error.
        residual_hu = (registered - reference)[0, 0][mask]
        loss = (residual_hu / 1000.0).square().mean()
        loss.backward()
        gradients = torch.stack([getattr(model, name).grad for name in names])
        if not torch.isfinite(loss) or not torch.isfinite(gradients).all():
            raise RuntimeError("Non-finite image loss or amplitude gradients")
        if step == 0 and not torch.all(gradients.abs() > 0):
            raise RuntimeError(
                "Expected nonzero image-loss gradients for all amplitudes"
            )
        history.append(
            {
                "step": step,
                "mse_hu2": float(loss.detach()) * 1e6,
                **{
                    name: float(gradient.detach())
                    for name, gradient in zip(names, gradients, strict=True)
                },
            }
        )
        optimizer.step()
        if step == 0 or (step + 1) % 20 == 0:
            print(
                f"  Step {step + 1}/{steps}: image MSE = {history[-1]['mse_hu2']:.2f} HU²",
                flush=True,
            )
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ct", type=Path, default=_project_root / "test/test_data/thorax/ct.mha"
    )
    parser.add_argument(
        "--labels", type=Path, default=_project_root / "test/test_data/thorax/mask.mha"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_project_root / "examples/output/api_differentiable_motion",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--spacing-mm", type=float, default=3.0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    args = parser.parse_args()
    if not 0 < args.spacing_mm < float("inf"):
        parser.error("--spacing-mm must be finite and positive")
    if args.steps < 1 or not 0 < args.learning_rate < float("inf"):
        parser.error("--steps and --learning-rate must be positive and finite")
    for path in (args.ct, args.labels):
        if not path.is_file():
            parser.error(f"Real-data input does not exist: {path}")

    print("[1/4] Loading real thorax CT and organ labels ...", flush=True)
    ct, masks = load_images(args.ct, args.labels, args.spacing_mm)
    print(
        f"[2/4] Preparing fixed direction bases on {ct.GetSize()} grid ...", flush=True
    )
    known_model = prepare_model(ct, masks, args.device)
    reference = torch.from_numpy(sitk.GetArrayFromImage(ct))[None, None].to(
        known_model.lung_basis
    )
    phase = 0.25
    # Create a controlled moving image from real anatomy. Its generating field
    # is saved for evaluation but is never passed to fit_ct_pair.
    with torch.no_grad():
        known_field = known_model(phase)
        moving = known_model.warp(reference, phase).detach()

    model = copy.deepcopy(known_model)
    initial_amplitudes = {"lr": 0.5, "ap": 1.0, "si": 2.5}
    with torch.no_grad():
        for axis, value in initial_amplitudes.items():
            # Invert softplus + the model's positive floor (1e-4 mm).
            getattr(model, f"raw_{axis}_amplitude").copy_(
                torch.log(torch.expm1(reference.new_tensor(value - 1e-4)))
            )
        initial_registered = warp_volume(
            moving, model(phase), model.spacing_xyz, model.direction_lps
        )
    # Evaluate in the reference lung/heart region, including a 10 mm shell.
    fit_mask_image = sitk.BinaryDilate(
        masks["lung"] | masks["heart"], [max(1, round(10 / s)) for s in ct.GetSpacing()]
    )
    fit_mask = torch.from_numpy(
        sitk.GetArrayFromImage(fit_mask_image).astype("bool")
    ).to(args.device)
    print("[3/4] Fitting motion from CT intensity loss ...", flush=True)
    history = fit_ct_pair(
        model,
        reference,
        moving,
        phase,
        fit_mask,
        steps=args.steps,
        learning_rate=args.learning_rate,
    )

    print("[4/4] Resampling moving CT into reference space and saving ...", flush=True)
    with torch.no_grad():
        fitted_field = model(phase)
        fitted = warp_volume(
            moving, fitted_field, model.spacing_xyz, model.direction_lps
        )

        def mse(image: torch.Tensor) -> float:
            return float((image - reference)[0, 0][fit_mask].square().mean())

        metrics = {
            "unregistered_mse_hu2": mse(moving),
            "initial_mse_hu2": mse(initial_registered),
            "fitted_mse_hu2": mse(fitted),
        }
        oracle = warp_volume(
            moving, known_field, model.spacing_xyz, model.direction_lps
        )
        metrics["known_field_roundtrip_mse_hu2"] = mse(oracle)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, image in {
        "ct_reference": reference[0, 0],
        "ct_deformed": moving[0, 0],
        "ct_initial_in_reference": initial_registered[0, 0],
        "ct_fitted_in_reference": fitted[0, 0],
        "difference_before": (moving - reference)[0, 0],
        "difference_after": (fitted - reference)[0, 0],
        "forward_field_known": known_field,
        "forward_field_fitted": fitted_field,
    }.items():
        save_image(image, ct, args.output_dir / f"{name}.mha")
    sitk.WriteImage(
        fit_mask_image, str(args.output_dir / "fit_mask.mha"), useCompression=True
    )
    with (args.output_dir / "loss_history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    summary = {
        "ct": str(args.ct),
        "labels": str(args.labels),
        "phase": phase,
        "reference_phase": model.reference_phase,
        "spacing_mm": args.spacing_mm,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "enable_abdomen": False,
        "field_units": "world/LPS mm",
        "field_mapping": "reference-to-moving; pull moving CT into reference space",
        "initial_amplitudes_mm": initial_amplitudes,
        "known_amplitudes_mm": {
            axis: float(
                known_model.physical_parameters()[f"{axis}_amplitude_mm"].detach()
            )
            for axis in initial_amplitudes
        },
        "fitted_amplitudes_mm": {
            axis: float(model.physical_parameters()[f"{axis}_amplitude_mm"].detach())
            for axis in initial_amplitudes
        },
        **metrics,
    }
    (args.output_dir / "fit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))
    print(
        f"Compare ct_reference.mha with ct_deformed.mha and ct_fitted_in_reference.mha in {args.output_dir}"
    )


if __name__ == "__main__":
    main()
