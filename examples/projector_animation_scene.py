"""Shared white presentation layout for the two fitting demos."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
from skimage.measure import marching_cubes
from scipy import ndimage
import SimpleITK as sitk
import torch

from api_differentiable_motion_example import load_images
from simcbctgenerator.projector import Volume, attenuation_from_hu
from simcbctgenerator.projector.fitting import ProjectionFitter

ROOT = Path(__file__).resolve().parent.parent
TEAL, ORANGE, INK, GREY = "#008d95", "#da701c", "#172d40", "#647889"


def arguments(description, folder, steps):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--ct", type=Path, default=ROOT / "test/test_data/thorax/ct.mha"
    )
    parser.add_argument(
        "--labels", type=Path, default=ROOT / "test/test_data/thorax/mask.mha"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "examples/output" / folder
    )
    parser.add_argument("--steps", type=int, default=steps)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--spacing-mm", type=float, default=3)
    parser.add_argument("--detector-size", type=int, default=128)
    args = parser.parse_args()
    assert args.steps > 0 and args.frames > 1 and args.fps > 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    return args


def load_scene(args):
    ct, masks = load_images(args.ct, args.labels, args.spacing_mm)
    hu = torch.tensor(sitk.GetArrayFromImage(ct), device="cuda")[None, None]
    mu = attenuation_from_hu(hu[0, 0])
    volume = Volume.from_sitk(ct, mu.cpu().numpy())
    affine = volume.world_from_ijk.data
    centre = np.array(
        ct.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in ct.GetSize()])
    )
    # A true lateral view: source on +LPS X, rays along -X, detector axes +Y/-Z.
    camera = np.eye(4)
    camera[:3, :3] = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]])
    camera[:3, 3] = centre + [650, 0, 0]
    camera = torch.tensor(camera, device="cuda", dtype=torch.float32)[None]
    n = args.detector_size
    intrinsics = mu.new_tensor(
        [[[1000 * n / 700, 0, n / 2], [0, 1000 * n / 700, n / 2], [0, 0, 1]]]
    )
    fitter = ProjectionFitter(mu, volume, intrinsics, (n, n), step=0.1)
    # Mesh only the supplied lung label, with a closed surface at image boundaries.
    lung = sitk.GetArrayFromImage(masks["lung"]).astype(np.float32)
    vertices, faces, _, _ = marching_cubes(np.pad(lung, 1), level=0.5, step_size=2)
    vertices = (vertices[:, ::-1] - 1) @ affine[:3, :3].T + affine[:3, 3]
    sitk.WriteImage(ct, str(args.output_dir / "ct_reference.mha"))
    return ct, masks, hu, fitter, camera, vertices, faces


def animate(
    args,
    *,
    losses,
    projections,
    target,
    vertices,
    faces,
    cameras,
    reference_camera,
    intrinsics,
    filename,
    target_vertices=None,
):
    """One mesh and projection per recorded frame; losses include every iteration."""
    indices = np.unique(np.linspace(0, args.steps, args.frames).astype(int))
    assert len(vertices) == len(cameras) == len(projections) == len(indices)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": GREY,
            "axes.titlecolor": INK,
        }
    )
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
    ax = fig.add_axes([-0.02, 0.02, 0.54, 0.96], projection="3d", facecolor="white")
    mesh = Poly3DCollection(
        vertices[0][faces], facecolor=TEAL, edgecolor="none", alpha=0.36
    )
    ax.add_collection3d(mesh)
    if target_vertices is not None:
        ax.add_collection3d(
            Poly3DCollection(
                target_vertices[faces], facecolor=ORANGE, edgecolor="none", alpha=0.12
            )
        )
    # A faint external body surface gives the lungs anatomical context.
    ct = sitk.ReadImage(str(args.output_dir / "ct_reference.mha"))
    body = sitk.GetArrayFromImage(ct) > -350
    labels, _ = ndimage.label(body)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    body = labels == sizes.argmax()
    body = np.stack([ndimage.binary_fill_holes(section) for section in body])
    body = ndimage.gaussian_filter(body.astype(float), 1)
    outline, outline_faces, _, _ = marching_cubes(np.pad(body, 1), 0.5, step_size=3)
    affine = np.array(ct.GetDirection()).reshape(3, 3) @ np.diag(ct.GetSpacing())
    outline = (outline[:, ::-1] - 1) @ affine.T + np.array(ct.GetOrigin())
    ax.add_collection3d(
        Poly3DCollection(
            outline[outline_faces], facecolor=GREY, edgecolor="none", alpha=0.055
        )
    )
    show_cone = target_vertices is None
    points = np.vstack((np.concatenate(vertices), outline))
    n = target.shape[-1]
    corners = np.array([[0, 0, 1], [n, 0, 1], [n, n, 1], [0, n, 1]])

    def detector_section(camera):
        rays = corners @ np.linalg.inv(intrinsics).T @ camera[:3, :3].T
        return camera[:3, 3] + rays * 650

    if show_cone:
        points = np.vstack(
            (
                points,
                np.asarray(cameras)[:, :3, 3],
                *(detector_section(c) for c in cameras),
            )
        )
        source = reference_camera[:3, 3]
        ax.scatter(*source, marker="x", color=ORANGE, s=65)
        ref_corners = detector_section(reference_camera)
        for corner in ref_corners:
            ax.plot(
                *np.stack((source, corner)).T,
                color=ORANGE,
                alpha=0.18,
                lw=0.8,
                linestyle="--",
            )
    lo, hi = points.min(0) - 20, points.max(0) + 20
    for setter, a, b in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lo, hi):
        setter(a, b)
    ax.set_box_aspect(hi - lo, zoom=1.17)
    ax.view_init(elev=18, azim=-65)
    ax.set_axis_off()
    cone_artists = []

    loss_ax = fig.add_axes([0.57, 0.61, 0.40, 0.35], facecolor="white")
    loss_ax.set_yscale("log")
    loss_ax.set_xlim(0, args.steps)
    loss_ax.set_ylim(max(min(losses) * 0.6, 1e-12), max(losses) * 1.5)
    loss_ax.set_xlabel("Optimization iteration")
    loss_ax.set_ylabel("Projection MSE")
    loss_ax.spines[["top", "right"]].set_visible(False)
    loss_ax.grid(color="#dce4e9", alpha=0.7)
    (loss_line,) = loss_ax.plot([], [], color=TEAL, lw=2.5)
    metric = fig.text(0.56, 0.51, "", fontsize=15, weight="bold")
    vmax = max(target.max(), np.max(projections))
    error_max = np.abs(projections[0] - target).max()
    artists = []
    for col, label in enumerate(("Target", "Current", "Absolute error")):
        panel = fig.add_axes([0.485 + col * 0.17, 0.035, 0.165, 0.405])
        values = (
            target
            if col == 0
            else projections[0]
            if col == 1
            else np.abs(projections[0] - target)
        )
        artists.append(
            panel.imshow(
                values,
                cmap="gray_r" if col < 2 else "Reds",
                vmin=0,
                vmax=vmax if col < 2 else error_max,
                interpolation="nearest",
            )
        )
        panel.set_title(label, fontsize=14, pad=12)
        panel.axis("off")
    frames = []
    for frame, iteration in enumerate(indices):
        mesh.set_verts(vertices[frame][faces])
        camera = cameras[frame]
        for artist in cone_artists:
            artist.remove()
        cone_artists = []
        if show_cone:
            source = camera[:3, 3]
            section = detector_section(camera)
            cone_artists.append(ax.scatter(*source, color=TEAL, s=65, depthshade=False))
            for corner in section:
                cone_artists += ax.plot(
                    *np.stack((source, corner)).T, color=TEAL, alpha=0.5, lw=1
                )
            cone_artists += ax.plot(
                *np.vstack((section, section[0])).T, color=TEAL, alpha=0.6, lw=1
            )
            walls = [[source, section[k], section[(k + 1) % 4]] for k in range(4)]
            cone = Poly3DCollection(
                walls, facecolor=TEAL, edgecolor="none", alpha=0.035
            )
            ax.add_collection3d(cone)
            cone_artists.append(cone)
            trajectory = np.asarray(cameras[: frame + 1])[:, :3, 3]
            cone_artists += ax.plot(*trajectory.T, color=TEAL, lw=2)
        loss_line.set_data(np.arange(iteration + 1), losses[: iteration + 1])
        metric.set_text(
            f"MSE {losses[iteration]:.3e}   |   {100 * (1 - losses[iteration] / losses[0]):.1f}% reduction"
        )
        artists[1].set_data(projections[frame])
        artists[2].set_data(np.abs(projections[frame] - target))
        fig.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(
                colors=256
            )
        )
        if frame in (0, len(indices) - 1):
            fig.savefig(
                args.output_dir / f"frame_{iteration:03d}.png", facecolor="white"
            )
        if (frame + 1) % 20 == 0:
            print(f"Rendered {frame + 1}/{len(indices)}", flush=True)
    durations = [round(1000 / args.fps)] * len(frames)
    durations[0], durations[-1] = 1200, 2500
    frames[0].save(
        args.output_dir / filename,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
    )
    plt.close(fig)
    print(f"Saved {args.output_dir / filename}", flush=True)
