"""Presentation GIF: real thorax CT, camera optimization and projection loss.

uv run --extra evaluation --extra cuda-projector python examples/animate_projector_fitting.py
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
from skimage.measure import marching_cubes
import SimpleITK as sitk
import torch

from api_differentiable_projector_example import camera_geometry
from simcbctgenerator.projector import CameraPose, Volume, geo
from simcbctgenerator.projector.fitting import ProjectionFitter

ROOT = Path(__file__).resolve().parent.parent
BG, PANEL, TEXT, MUTED = "#0b1220", "#111e30", "#ecf2fa", "#91a5bf"
COLORS = ("#38ddca", "#ffb35c")


def fit_scene(args):
    ct = sitk.ReadImage(str(args.ct), sitk.sitkFloat32)
    size = np.ceil(np.array(ct.GetSize()) * ct.GetSpacing() / args.spacing_mm).astype(
        int
    )
    ct = sitk.Resample(
        ct,
        size.tolist(),
        sitk.Transform(),
        sitk.sitkLinear,
        ct.GetOrigin(),
        [args.spacing_mm] * 3,
        ct.GetDirection(),
        -1000,
    )
    hu = sitk.GetArrayFromImage(ct)
    mu = torch.tensor(np.maximum(hu + 1000, 0) / 53220, device="cuda")
    affine = np.eye(4)
    affine[:3, :3] = np.array(ct.GetDirection()).reshape(3, 3) @ np.diag(
        ct.GetSpacing()
    )
    affine[:3, 3] = ct.GetOrigin()
    volume = Volume(
        mu.cpu().numpy().transpose(2, 1, 0),
        anatomical_from_IJK=geo.FrameTransform(affine),
    )
    cameras, intrinsics = camera_geometry(ct, args.detector_size, "cuda")
    cameras, intrinsics = cameras.float(), intrinsics.float()
    fitter = ProjectionFitter(
        mu, volume, intrinsics, (args.detector_size,) * 2, step=0.1
    )
    with torch.no_grad():
        target = fitter.project(mu, cameras)
    pose = CameraPose(cameras)
    with torch.no_grad():
        pose.translation[:] = pose.translation.new_tensor([4, -3, 2])
        pose.rotation[:] = pose.rotation.new_tensor([0.01, -0.012, 0.008])
    optimizer = torch.optim.Adam(
        [
            {"params": [pose.rotation], "lr": 0.001},
            {"params": [pose.translation], "lr": 0.1},
        ]
    )
    losses, poses, predictions = [], [], []
    for iteration in range(args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(iteration < args.steps):
            current = pose()
            prediction = fitter.project(mu, current)
            loss = (prediction - target).square().mean()
        losses.append(loss.item())
        poses.append(current.detach().cpu().numpy())
        predictions.append(prediction.detach().cpu().numpy())
        if iteration < args.steps:
            loss.backward()
            optimizer.step()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(ct, str(args.output_dir / "ct_reference.mha"))
    np.savez_compressed(
        args.output_dir / "optimization.npz",
        losses=losses,
        poses=poses,
        projections=predictions,
        target=target.cpu().numpy(),
        reference_cameras=cameras.cpu().numpy(),
        intrinsics=intrinsics.cpu().numpy(),
    )
    print(f"Projection MSE: {losses[0]:.6g} -> {losses[-1]:.6g}", flush=True)
    return ct, hu, affine


def surface(hu, affine, level, color, alpha):
    vertices, faces, _, _ = marching_cubes(hu, level=level, step_size=2)
    points = vertices[:, ::-1] @ affine[:3, :3].T + affine[:3, 3]
    mesh = Poly3DCollection(
        points[faces], facecolor=color, edgecolor="none", alpha=alpha
    )
    return mesh


def style_axis(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#304057")
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.grid(color="#304057", alpha=0.4)


def animate(args, ct, hu, affine):
    with np.load(args.output_dir / "optimization.npz") as data:
        losses, poses, projections, target, reference, intrinsics = [
            data[key]
            for key in (
                "losses",
                "poses",
                "projections",
                "target",
                "reference_cameras",
                "intrinsics",
            )
        ]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": TEXT,
            "axes.titlecolor": TEXT,
            "font.size": 11,
        }
    )
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG)
    fig.text(0.04, 0.94, "Fitting the camera to the CT", fontsize=27, weight="bold")
    fig.text(
        0.04,
        0.895,
        "REAL THORAX CT   /   DIFFERENTIABLE PROJECTION   /   TWO VIEWS",
        color=MUTED,
        fontsize=11,
    )
    status = fig.text(0.96, 0.945, "", ha="right", fontsize=14, color=COLORS[0])

    ax3 = fig.add_axes([0.005, 0.20, 0.565, 0.66], projection="3d", facecolor=BG)
    ax3.add_collection3d(surface(hu, affine, -350, "#8aabc5", 0.09))
    ax3.add_collection3d(surface(hu, affine, 220, "#e3eaf1", 0.55))
    centre = np.array(
        ct.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in ct.GetSize()])
    )
    all_points = np.vstack(
        (
            reference[:, :3, 3],
            centre[None] + [-260, -260, -150],
            centre[None] + [260, 260, 150],
        )
    )
    lower, upper = all_points.min(0) - 70, all_points.max(0) + 70
    for setter, lo, hi in zip((ax3.set_xlim, ax3.set_ylim, ax3.set_zlim), lower, upper):
        setter(lo, hi)
    ax3.set_box_aspect(upper - lower)
    ax3.view_init(elev=23, azim=-55)
    ax3.set_axis_off()
    fig.text(0.045, 0.825, "01   CT & CAMERA GEOMETRY", color=MUTED, fontsize=10)
    fig.text(0.045, 0.265, "●  View 1", color=COLORS[0], fontsize=11)
    fig.text(0.135, 0.265, "●  View 2", color=COLORS[1], fontsize=11)
    fig.text(0.225, 0.265, "×  Reference sources", color=TEXT, fontsize=11)
    for source in reference[:, :3, 3]:
        ax3.scatter(*source, marker="x", s=70, color=TEXT)

    drift = fig.add_axes([0.075, 0.09, 0.405, 0.12])
    style_axis(drift)
    drift.set_title(
        "Camera-source paths · enlarged XY detail", fontsize=10, loc="left", pad=8
    )
    offsets = poses[:, :, :3, 3] - reference[None, :, :3, 3]
    drift.set_xlim(offsets[..., 0].min() - 0.6, offsets[..., 0].max() + 0.6)
    drift.set_ylim(offsets[..., 1].min() - 0.6, offsets[..., 1].max() + 0.6)
    drift.set_xlabel("LPS X offset from reference source (mm)", fontsize=9)
    drift.set_ylabel("Y offset (mm)", fontsize=9)
    drift.scatter([0], [0], color=TEXT, marker="x", s=40)
    paths = [drift.plot([], [], color=c, lw=2)[0] for c in COLORS]
    dots = [drift.plot([], [], "o", color=c, ms=5)[0] for c in COLORS]

    loss_ax = fig.add_axes([0.625, 0.55, 0.335, 0.275])
    style_axis(loss_ax)
    loss_ax.set_title(
        "02   PROJECTION ALIGNMENT", loc="left", fontsize=10, color=MUTED, pad=16
    )
    loss_ax.set_yscale("log")
    loss_ax.set_xlim(0, args.steps)
    loss_ax.set_ylim(max(losses.min() * 0.65, 1e-12), losses.max() * 1.5)
    loss_ax.set_xlabel("Optimization iteration")
    loss_ax.set_ylabel("Projection MSE")
    (loss_line,) = loss_ax.plot([], [], lw=2.6, color=COLORS[0])
    (loss_dot,) = loss_ax.plot([], [], "o", color=COLORS[0], ms=6)
    metric = fig.text(0.625, 0.465, "", fontsize=15, weight="bold")
    fig.text(
        0.625, 0.418, "03   PROJECTIONS   ·   VIEW 1 / VIEW 2", color=MUTED, fontsize=10
    )
    vmax = max(target.max(), projections.max())
    error_max = np.abs(projections[0] - target).max()
    image_artists = []
    for row in range(2):
        row_artists = []
        for col, title in enumerate(("Target", "Current", "Absolute error")):
            ax = fig.add_axes([0.615 + col * 0.12, 0.225 - row * 0.15, 0.112, 0.145])
            values = (
                target[row]
                if col == 0
                else projections[0, row]
                if col == 1
                else np.abs(projections[0, row] - target[row])
            )
            artist = ax.imshow(
                values,
                cmap="gray" if col < 2 else "magma",
                vmin=0,
                vmax=vmax if col < 2 else error_max,
                interpolation="nearest",
            )
            ax.set_axis_off()
            if row == 0:
                ax.set_title(title, fontsize=10, pad=7)
            row_artists.append(artist)
        image_artists.append(row_artists)
    fig.text(
        0.625,
        0.052,
        "Fixed intensity / error scales throughout",
        fontsize=9,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.018,
        "Nearest-neighbour forward · trilinear camera-gradient surrogate · CT stays fixed",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.96,
        0.018,
        "Projection agreement does not imply unique pose recovery",
        ha="right",
        color=MUTED,
        fontsize=9,
    )

    dynamic, frames = [], []
    indices = np.unique(np.linspace(0, args.steps, args.frames).astype(int))
    corners = np.array(
        [
            [0, 0, 1],
            [args.detector_size, 0, 1],
            [args.detector_size, args.detector_size, 1],
            [0, args.detector_size, 1],
        ]
    )
    for iteration in indices:
        for artist in dynamic:
            artist.remove()
        dynamic = []
        for view, color in enumerate(COLORS):
            camera = poses[iteration, view]
            source = camera[:3, 3]
            rays = corners @ np.linalg.inv(intrinsics[view]).T @ camera[:3, :3].T
            endpoints = source + rays * 650  # Frustum section at 650 mm camera depth.
            dynamic.append(ax3.scatter(*source, s=65, color=color, depthshade=False))
            for endpoint in endpoints:
                dynamic += ax3.plot(
                    *np.stack((source, endpoint)).T, color=color, alpha=0.3, lw=0.8
                )
            dynamic += ax3.plot(
                *np.vstack((endpoints, endpoints[0])).T, color=color, alpha=0.5, lw=1
            )
            trajectory = poses[: iteration + 1, view, :3, 3]
            dynamic += ax3.plot(*trajectory.T, color=color, lw=2)
            paths[view].set_data(
                offsets[: iteration + 1, view, 0], offsets[: iteration + 1, view, 1]
            )
            dots[view].set_data(
                [offsets[iteration, view, 0]], [offsets[iteration, view, 1]]
            )
            image_artists[view][1].set_data(projections[iteration, view])
            image_artists[view][2].set_data(
                np.abs(projections[iteration, view] - target[view])
            )
        loss_line.set_data(np.arange(iteration + 1), losses[: iteration + 1])
        loss_dot.set_data([iteration], [losses[iteration]])
        status.set_text(f"ITERATION {iteration:03d} / {args.steps}")
        reduction = 100 * (1 - losses[iteration] / losses[0])
        metric.set_text(
            f"MSE  {losses[iteration]:.3e}     |     {reduction:.1f}% reduction"
        )
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(rgb).quantize(colors=256))
        if iteration in (0, args.steps):
            fig.savefig(args.output_dir / f"frame_{iteration:03d}.png", facecolor=BG)
        if len(frames) % 10 == 0:
            print(f"Rendered {len(frames)} / {len(indices)} frames", flush=True)
    durations = [round(1000 / args.fps)] * len(frames)
    durations[0], durations[-1] = 1200, 2500
    frames[0].save(
        args.output_dir / "camera_fitting.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
    )
    plt.close(fig)
    (args.output_dir / "summary.json").write_text(
        json.dumps(
            {
                "initial_mse": float(losses[0]),
                "final_mse": float(losses[-1]),
                "frames": len(frames),
                "steps": args.steps,
                "spacing_mm": args.spacing_mm,
                "description": "Actual optimizer states; real CT, rendered targets; paths show optimization, not acquisition time.",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {args.output_dir / 'camera_fitting.gif'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ct", type=Path, default=ROOT / "test/test_data/thorax/ct.mha"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "examples/output/animated_projector_fitting",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--spacing-mm", type=float, default=6)
    parser.add_argument("--detector-size", type=int, default=96)
    args = parser.parse_args()
    assert args.steps > 0 and args.frames > 1 and args.fps > 0 and args.spacing_mm > 0
    torch.set_num_threads(4)
    ct, hu, affine = fit_scene(args)
    animate(args, ct, hu, affine)


if __name__ == "__main__":
    main()
