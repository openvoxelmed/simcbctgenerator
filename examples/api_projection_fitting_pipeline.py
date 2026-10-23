"""Fit supplied real-data projections using the public pipeline.

Geometry NPZ keys: camera_to_world (V,4,4), intrinsics (V,3,3).
Projection MHA array: (V,H,W), log attenuation. CT: HU, LPS coordinates.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk

from simcbctgenerator.api import ProjectionFittingPipeline


def save_comparison(result, output_dir):
    output = Path(output_dir)
    target = sitk.GetArrayFromImage(
        sitk.ReadImage(str(output / "projections_target.mha"))
    )
    initial = result.initial_projections.cpu().numpy()
    fitted = result.projections.cpu().numpy()
    fig, axes = plt.subplots(
        len(target),
        4,
        figsize=(13, 3 * len(target)),
        squeeze=False,
        layout="constrained",
    )
    vmax = max(values.max() for values in (target, initial, fitted))
    for view, row in enumerate(axes):
        for ax, values, label in zip(
            row[:3], (target, initial, fitted), ("Target", "Initial", "Fitted")
        ):
            ax.imshow(
                values[view], cmap="gray", vmin=0, vmax=vmax, interpolation="nearest"
            )
            ax.set_title(f"{label} · view {view + 1}")
            ax.axis("off")
        row[3].semilogy(result.projection_losses)
        row[3].set_xlabel("Iteration")
        row[3].set_ylabel("Projection MSE")
    fig.savefig(output / "projection_fit.png", dpi=160)
    plt.close(fig)


def save_ct_comparison(output_dir, has_moving_ct):
    output = Path(output_dir)
    names = ["ct_reference", "ct_deformed_fitted"]
    names += (
        ["ct_moving_target", "ct_target_in_reference_space"]
        if has_moving_ct
        else ["ct_fitted_roundtrip"]
    )
    images = [sitk.ReadImage(str(output / f"{name}.mha")) for name in names]
    arrays = [sitk.GetArrayFromImage(image) for image in images]
    sx, sy, sz = images[0].GetSpacing()
    fig, axes = plt.subplots(
        3, len(names), figsize=(4 * len(names), 9), layout="constrained"
    )
    for axis, aspect in enumerate((sy / sx, sz / sx, sz / sy)):
        for column, (name, values) in enumerate(zip(names, arrays)):
            ax = axes[axis, column]
            ax.imshow(
                np.take(values, values.shape[axis] // 2, axis=axis),
                cmap="gray",
                vmin=-1000,
                vmax=300,
                aspect=aspect,
                interpolation="nearest",
            )
            ax.set_title(name.removeprefix("ct_").replace("_", " "))
            ax.axis("off")
    fig.savefig(output / "ct_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct", required=True)
    parser.add_argument("--projections", required=True)
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--mode", choices=("pose", "motion"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--moving-ct", help="Optional moving CT on the reference grid")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--smoothness", type=float, default=0.01)
    args = parser.parse_args()
    pipeline = ProjectionFittingPipeline(
        steps=args.steps, n_samples=args.n_samples, smoothness=args.smoothness
    )
    result = pipeline.run(
        args.ct,
        args.projections,
        args.geometry,
        args.output_dir,
        mode=args.mode,
        moving_ct_path=args.moving_ct,
    )
    save_comparison(result, args.output_dir)
    if args.mode == "motion":
        save_ct_comparison(args.output_dir, args.moving_ct is not None)
    print(
        f"Projection MSE: {result.projection_losses[0]:.6g} -> {result.projection_losses[-1]:.6g}"
    )
    print(f"Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
