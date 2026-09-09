"""Fit pose and motion on real CT with nearest CUDA forward throughout.

uv run --extra evaluation --extra cuda-projector python examples/api_native_projector_fitting.py
"""

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
import torch

from api_differentiable_motion_example import load_images, prepare_model, save_image
from api_differentiable_projector_example import attenuation, camera_geometry, fit
from validate_projector_nearest import benchmark
from simcbctgenerator.motion.field_operations import warp_volume
from simcbctgenerator.projector import CameraPose, Volume, geo
from simcbctgenerator.projector.torch_cuda import (
    CudaProjector,
    prepare_differentiable_geometry,
)


def save_fit_plot(target, initial, fitted, losses, path):
    target, initial, fitted = [
        x.detach().cpu().numpy()[:, 0] for x in (target, initial, fitted)
    ]
    fig, axes = plt.subplots(
        len(target),
        4,
        figsize=(13, 3 * len(target)),
        layout="constrained",
        squeeze=False,
    )
    vmax = max(target.max(), initial.max(), fitted.max())
    for view, row in enumerate(axes):
        for ax, values, label in zip(
            row[:3], (target, initial, fitted), ("Target NN", "Initial NN", "Fitted NN")
        ):
            ax.imshow(
                values[view], cmap="gray", vmin=0, vmax=vmax, interpolation="nearest"
            )
            ax.set_title(f"{label} · view {view + 1}")
            ax.axis("off")
        row[3].plot(losses)
        row[3].set_yscale("log")
        row[3].set_xlabel("Iteration")
        row[3].set_ylabel("Nearest-forward projection MSE")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def pose_errors(rotation, translation):
    """The known camera correction is zero in this controlled experiment."""
    return {
        "rotation_degrees": torch.rad2deg(
            torch.linalg.vector_norm(rotation, dim=-1)
        ).tolist(),
        "translation_mm": torch.linalg.vector_norm(translation, dim=-1).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "examples/output/native_projector_fitting",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--spacing-mm", type=float, default=6)
    parser.add_argument("--step-mm", type=float, default=0.1)
    parser.add_argument("--detector-size", type=int, default=64)
    args = parser.parse_args()
    assert args.steps > 0 and args.step_mm > 0
    torch.set_num_threads(4)
    ct, masks = load_images(
        ROOT / "test/test_data/thorax/ct.mha",
        ROOT / "test/test_data/thorax/mask.mha",
        args.spacing_mm,
    )
    reference = torch.tensor(sitk.GetArrayFromImage(ct), device="cuda")[None, None]
    affine = np.eye(4)
    affine[:3, :3] = np.array(ct.GetDirection()).reshape(3, 3) @ np.diag(
        ct.GetSpacing()
    )
    affine[:3, 3] = ct.GetOrigin()
    volume = Volume(
        attenuation(reference)[0, 0].cpu().numpy().transpose(2, 1, 0),
        anatomical_from_IJK=geo.FrameTransform(affine),
    )
    cameras, intrinsics = camera_geometry(ct, args.detector_size, "cuda")
    native = CudaProjector(
        attenuation(reference)[0, 0], step=args.step_mm, pose_gradient="trilinear"
    )
    shape = (args.detector_size,) * 2

    def render(mu, poses):
        projections = []
        for view in range(len(poses)):
            native.update_volume(mu[view, 0].contiguous())
            geometry = prepare_differentiable_geometry(
                volume, poses[view], intrinsics[view]
            )
            projections.append(native.project(geometry, shape))
        return torch.stack(projections)[:, None]

    fixed_mu = attenuation(reference).expand(len(cameras), -1, -1, -1, -1)
    with torch.no_grad():
        pose_target = render(fixed_mu, cameras)
    pose = CameraPose(cameras)
    with torch.no_grad():
        pose.translation[:] = pose.translation.new_tensor([4, -3, 2])
        pose.rotation[:] = pose.rotation.new_tensor([0.01, -0.012, 0.008])
        pose_initial = render(fixed_mu, pose())
        initial_cameras = pose().detach().clone()
    initial_rotation = pose.rotation.detach().clone()
    initial_translation = pose.translation.detach().clone()
    optimizer = torch.optim.Adam(
        [
            {"params": [pose.rotation], "lr": 0.001},
            {"params": [pose.translation], "lr": 0.1},
        ]
    )
    pose_fitted, pose_losses = fit(
        optimizer,
        lambda: render(fixed_mu, pose()),
        pose_target,
        args.steps,
        "native pose",
    )

    known = prepare_model(ct, masks, "cuda")
    motion = copy.deepcopy(known)
    phase = 0.25
    axes = ("lr", "ap", "si")
    names = [f"raw_{axis}_amplitude" for axis in axes]
    for name, parameter in motion.named_parameters():
        parameter.requires_grad_(name in names)
    with torch.no_grad():
        for axis, value in zip(axes, (0.5, 1, 2.5)):
            getattr(motion, f"raw_{axis}_amplitude").copy_(
                torch.log(torch.expm1(reference.new_tensor(value - 1e-4)))
            )
        moving_target = known.warp(reference, phase)
        motion_target = render(attenuation(moving_target).expand_as(fixed_mu), cameras)

    def render_motion():
        moving = motion.warp(reference, phase)
        return render(attenuation(moving).expand_as(fixed_mu), cameras)

    with torch.no_grad():
        motion_initial = render_motion()
    optimizer = torch.optim.Adam([getattr(motion, name) for name in names], lr=0.1)
    motion_fitted, motion_losses = fit(
        optimizer, render_motion, motion_target, args.steps, "native motion"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in (("geometry", cameras), ("geometry_initial", initial_cameras)):
        np.savez(
            args.output_dir / f"{name}.npz",
            camera_to_world=values.cpu().numpy(),
            intrinsics=intrinsics.cpu().numpy(),
        )
    for name, values in (
        ("pose", (pose_target, pose_initial, pose_fitted)),
        ("motion", (motion_target, motion_initial, motion_fitted)),
    ):
        for label, values_tensor in zip(("target", "initial", "fitted"), values):
            sitk.WriteImage(
                sitk.GetImageFromArray(values_tensor[:, 0].detach().cpu().numpy()),
                str(args.output_dir / f"{name}_{label}.mha"),
            )
        save_fit_plot(
            *values,
            pose_losses if name == "pose" else motion_losses,
            args.output_dir / f"{name}_fit.png",
        )
    with torch.no_grad():
        moving_fitted = motion.warp(reference, phase)
        registered = warp_volume(
            moving_target, motion(phase), motion.spacing_xyz, motion.direction_lps
        )
        for name, data in (
            ("reference", reference),
            ("motion_target", moving_target),
            ("motion_fitted", moving_fitted),
            ("target_in_reference_space", registered),
        ):
            save_image(data[0, 0], ct, args.output_dir / f"ct_{name}.mha")
        save_image(motion(phase), ct, args.output_dir / "forward_field_fitted.mha")
        forward_timing = benchmark(lambda: render(fixed_mu, cameras), 20)

    def pose_step():
        pose.zero_grad()
        (render(fixed_mu, pose()) - pose_target).square().mean().backward()

    def motion_step():
        motion.zero_grad()
        (render_motion() - motion_target).square().mean().backward()

    report = {
        "forward_sampling": "original CUDA nearest",
        "ct_backward": "exact nearest adjoint",
        "camera_backward": "trilinear surrogate with entry-point derivatives; fixed sample count",
        "pose_loss": pose_losses,
        "motion_loss": motion_losses,
        "initial_rotation_radians": initial_rotation.tolist(),
        "fitted_rotation_radians": pose.rotation.tolist(),
        "initial_translation_mm": initial_translation.tolist(),
        "fitted_translation_mm": pose.translation.tolist(),
        "initial_pose_errors": pose_errors(initial_rotation, initial_translation),
        "fitted_pose_errors": pose_errors(pose.rotation, pose.translation),
        "known_amplitudes_mm": {
            axis: known.physical_parameters()[f"{axis}_amplitude_mm"].item()
            for axis in axes
        },
        "fitted_amplitudes_mm": {
            axis: motion.physical_parameters()[f"{axis}_amplitude_mm"].item()
            for axis in axes
        },
        "forward_two_views": forward_timing,
        "pose_forward_backward_two_views": benchmark(pose_step, 20),
        "motion_forward_backward_two_views": benchmark(motion_step, 20),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "volume_shape_zyx": list(reference.shape[2:]),
        "spacing_xyz_mm": ct.GetSpacing(),
        "detector_shape": shape,
        "step_mm": args.step_mm,
        "camera_to_world": cameras.tolist(),
        "intrinsics": intrinsics.tolist(),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Pose MSE: {pose_losses[0]:.6g} -> {pose_losses[-1]:.6g}")
    print(f"Motion MSE: {motion_losses[0]:.6g} -> {motion_losses[-1]:.6g}")
    print(f"Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
