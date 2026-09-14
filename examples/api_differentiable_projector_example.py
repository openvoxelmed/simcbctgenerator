"""Fit respiratory motion using nearest-neighbour projections of the real thorax CT.

uv run --extra motion python examples/api_differentiable_projector_example.py

Uses the real data and CuPy basis preparation from the motion example. Projection
and fitting use PyTorch. Nearest sampling is the default and preserves sharp
voxel sampling. Camera-pose fitting is a separate, explicitly enabled experiment:
--fit-pose --interpolation linear. Use validate_projector_nearest.py to measure
nearest-neighbour pose gradients without introducing interpolation.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))

import SimpleITK as sitk
import torch

from api_differentiable_motion_example import load_images, prepare_model, save_image
from simcbctgenerator.projector import (
    CBCT,
    CameraPose,
    TorchProjector,
    attenuation_from_hu,
    geo,
)


def attenuation(ct: torch.Tensor) -> torch.Tensor:
    """Match the existing monochromatic HU-to-mm^-1 conversion."""
    return attenuation_from_hu(ct)


def camera_geometry(ct: sitk.Image, detector_size: int, device: str):
    centre_index = [(size - 1) / 2 for size in ct.GetSize()]
    centre = ct.TransformContinuousIndexToPhysicalPoint(centre_index)
    cameras = []
    for angle in (0, 60):
        camera = CBCT(
            isocenter=geo.point(*centre),
            alpha=angle,
            sensor_height=detector_size,
            sensor_width=detector_size,
            pixel_size=768 / detector_size,
            source_to_detector_distance=1000,
            source_to_isocenter_vertical_distance=650,
            rotate_camera_left=False,
        )
        cameras.append(camera.get_camera_projection())
    poses = torch.stack(
        [torch.tensor(camera.world_from_camera3d.data) for camera in cameras]
    ).to(device)
    intrinsics = torch.stack(
        [torch.tensor(camera.intrinsic.data) for camera in cameras]
    ).to(device)
    return poses, intrinsics


def fit(optimizer, render, target, steps: int, name: str):
    """Backpropagate projection MSE through the supplied tensor computation."""
    losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        prediction = render()
        loss = (prediction - target).square().mean()
        loss.backward()
        gradients = [
            parameter.grad
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        assert torch.isfinite(loss), "Non-finite projection loss"
        assert all(
            gradient is not None and torch.isfinite(gradient).all()
            for gradient in gradients
        )
        if step == 0:
            assert all(gradient.abs().sum() > 0 for gradient in gradients), (
                "Missing gradient path"
            )
        optimizer.step()
        losses.append(loss.item())
        if step == 0 or (step + 1) % 20 == 0:
            print(f"  {name} {step + 1}/{steps}: MSE {loss.item():.6g}", flush=True)
    with torch.no_grad():
        prediction = render()
        losses.append((prediction - target).square().mean().item())
    return prediction, losses


def main():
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
        default=_project_root / "examples/output/api_differentiable_projector",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--spacing-mm", type=float, default=6.0)
    parser.add_argument("--detector-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--interpolation", choices=("nearest", "linear"), default="nearest"
    )
    parser.add_argument("--fit-pose", action="store_true")
    args = parser.parse_args()
    assert args.steps > 0 and args.detector_size > 0 and args.spacing_mm > 0
    assert not args.fit_pose or args.interpolation == "linear", (
        "The tested nearest gather has no pose autograd connection. "
        "Use validate_projector_nearest.py to reproduce, or explicitly select --interpolation linear."
    )
    torch.set_num_threads(4)

    print("[1/4] Loading real CT and preparing motion bases ...", flush=True)
    ct, masks = load_images(args.ct, args.labels, args.spacing_mm)
    known_motion = prepare_model(ct, masks, args.device)
    reference = torch.from_numpy(sitk.GetArrayFromImage(ct))[None, None].to(args.device)
    cameras, intrinsics = camera_geometry(ct, args.detector_size, args.device)
    views = cameras.shape[0]
    projector = TorchProjector(
        tuple(reference.shape[2:]),
        (args.detector_size, args.detector_size),
        spacing_xyz=reference.new_tensor(ct.GetSpacing()),
        origin_lps=reference.new_tensor(ct.GetOrigin()),
        direction_lps=reference.new_tensor(ct.GetDirection()).reshape(3, 3),
        step_mm=args.spacing_mm / 2,
        ray_chunk_size=1024,
        interpolation=args.interpolation,
    )
    if args.compile:
        projector = torch.compile(projector, fullgraph=True)

    reference_mu = attenuation(reference).expand(views, -1, -1, -1, -1)
    projection_outputs = {}
    pose_summary = {}
    if args.fit_pose:
        print("[2/4] Fitting six camera-pose parameters per view ...", flush=True)
        with torch.no_grad():
            pose_target = projector(reference_mu, cameras, intrinsics)
        pose = CameraPose(cameras)
        with torch.no_grad():
            pose.translation[:] = reference.new_tensor([4.0, -3.0, 2.0])
            pose.rotation[:] = reference.new_tensor([0.01, -0.012, 0.008])
            pose_initial = projector(reference_mu, pose(), intrinsics)
        optimizer = torch.optim.Adam(
            [
                {"params": [pose.rotation], "lr": 0.001},
                {"params": [pose.translation], "lr": 0.1},
            ]
        )
        pose_fitted, pose_losses = fit(
            optimizer,
            lambda: projector(reference_mu, pose(), intrinsics),
            pose_target,
            args.steps,
            "pose",
        )

        projection_outputs.update(
            pose_target=pose_target, pose_initial=pose_initial, pose_fitted=pose_fitted
        )
        pose_summary = {
            "pose_loss": pose_losses,
            "fitted_camera_to_world": pose().detach().tolist(),
        }

    print("[3/4] Fitting motion amplitudes from projection loss ...", flush=True)
    phase = 0.25
    with torch.no_grad():
        moving_target = known_motion.warp(reference, phase)
        motion_target = projector(
            attenuation(moving_target).expand(views, -1, -1, -1, -1),
            cameras,
            intrinsics,
        )
    motion = copy.deepcopy(known_motion)
    axes = ("lr", "ap", "si")
    amplitude_names = [f"raw_{axis}_amplitude" for axis in axes]
    for name, parameter in motion.named_parameters():
        parameter.requires_grad_(name in amplitude_names)
    with torch.no_grad():
        for axis, value in zip(axes, (0.5, 1.0, 2.5), strict=True):
            getattr(motion, f"raw_{axis}_amplitude").copy_(
                torch.log(torch.expm1(reference.new_tensor(value - 1e-4)))
            )

    def render_motion():
        moving = motion.warp(reference, phase)
        return projector(
            attenuation(moving).expand(views, -1, -1, -1, -1), cameras, intrinsics
        )

    with torch.no_grad():
        motion_initial = render_motion()
    optimizer = torch.optim.Adam(
        [getattr(motion, name) for name in amplitude_names], lr=0.1
    )
    motion_fitted, motion_losses = fit(
        optimizer, render_motion, motion_target, args.steps, "motion"
    )

    print("[4/4] Saving projections, fitted CT, and errors ...", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    projection_outputs.update(
        motion_target=motion_target,
        motion_initial=motion_initial,
        motion_fitted=motion_fitted,
    )
    for name, projection in projection_outputs.items():
        # Stack layout (view,row,column); third axis indexes views, not physical z.
        image = sitk.GetImageFromArray(projection[:, 0].detach().cpu().numpy())
        sitk.WriteImage(
            image, str(args.output_dir / f"{name}.mha"), useCompression=True
        )
    with torch.no_grad():
        moving_fitted = motion.warp(reference, phase)
        save_image(reference[0, 0], ct, args.output_dir / "ct_reference.mha")
        save_image(moving_target[0, 0], ct, args.output_dir / "ct_motion_target.mha")
        save_image(moving_fitted[0, 0], ct, args.output_dir / "ct_motion_fitted.mha")
        save_image(motion(phase), ct, args.output_dir / "forward_field_fitted.mha")

    # Warmed forward latency on this actual scene, excluding preprocessing.
    with torch.no_grad():
        for _ in range(3):
            projector(reference_mu, cameras, intrinsics)
        if args.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            projector(reference_mu, cameras, intrinsics)
        if args.device == "cuda":
            torch.cuda.synchronize()
        forward_ms = (time.perf_counter() - start) * 100
    summary = {
        **pose_summary,
        "interpolation": args.interpolation,
        "pose_fitted": args.fit_pose,
        "motion_loss": motion_losses,
        "known_camera_to_world": cameras.tolist(),
        "known_amplitudes_mm": {
            axis: known_motion.physical_parameters()[f"{axis}_amplitude_mm"].item()
            for axis in axes
        },
        "fitted_amplitudes_mm": {
            axis: motion.physical_parameters()[f"{axis}_amplitude_mm"].item()
            for axis in axes
        },
        "forward_ms_for_two_views": forward_ms,
        "compiled": args.compile,
        "device": args.device,
        "torch_version": torch.__version__,
        "volume_shape": list(reference.shape[2:]),
        "detector_shape": [args.detector_size] * 2,
        "voxel_spacing_mm": list(ct.GetSpacing()),
        "ray_step_mm": args.spacing_mm / 2,
        "intrinsics": intrinsics.tolist(),
        "phase": phase,
    }
    (args.output_dir / "fit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if args.fit_pose:
        print(f"Pose MSE: {pose_losses[0]:.6g} -> {pose_losses[-1]:.6g}")
    print(f"Motion MSE: {motion_losses[0]:.6g} -> {motion_losses[-1]:.6g}")
    print(f"Warmed projection latency for two views: {forward_ms:.2f} ms")
    print(f"Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
