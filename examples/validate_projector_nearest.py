"""Compare nearest-neighbour projectors and measure camera/CT gradients.

Uses the real thorax CT and the unchanged CUDA kernel as the forward reference.
Run: uv run --extra evaluation python examples/validate_projector_nearest.py --compile
"""

import argparse
import json
import sys
from time import perf_counter
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import SimpleITK as sitk
import torch

from api_differentiable_motion_example import load_images
from simcbctgenerator.projector import (
    CBCT,
    CameraPose,
    TorchProjector,
    Volume,
    geo,
)
from simcbctgenerator.projector.legacy import Projector
from simcbctgenerator.projector.core import Projector as SimulationProjector


def benchmark(function, repeats):
    """Synchronized wall time, excluding initialization and three warmup calls."""
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    durations = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = perf_counter()
        function()
        torch.cuda.synchronize()
        durations.append(1000 * (perf_counter() - start))
    return {
        "median_ms": float(np.median(durations)),
        "min_ms": min(durations),
        "max_ms": max(durations),
        "repeats": repeats,
    }


def save_comparison(expected, actual, step_mm, path, *, compiled=False, new_label=None):
    """Identical projection windows and an explicitly scaled signed error map."""
    difference = actual - expected
    limit = max(float(np.abs(difference).max()), 1e-8)
    fig, axes = plt.subplots(4, 3, figsize=(12, 13), layout="constrained")
    for row, angle in enumerate((0, 37, 90, 147)):
        for col, values in enumerate((expected, actual)):
            projection = axes[row, col].imshow(
                values[row],
                cmap="gray",
                vmin=0,
                vmax=max(float(expected.max()), float(actual.max())),
                interpolation="nearest",
            )
        error = axes[row, 2].imshow(
            difference[row],
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
        )
        axes[row, 0].set_ylabel(f"View {angle}°")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, title in zip(
        axes[0],
        (
            "Legacy CUDA",
            new_label
            or ("PyTorch compiled nearest" if compiled else "PyTorch nearest"),
            "PyTorch − CUDA (magnified)",
        ),
    ):
        ax.set_title(title)
    fig.colorbar(projection, ax=axes[:, :2], shrink=0.7, label="Line integral")
    fig.colorbar(
        error, ax=axes[:, 2], shrink=0.7, label="Signed line-integral difference"
    )
    relative = np.linalg.norm(difference) / np.linalg.norm(expected)
    fig.suptitle(
        f"Real thorax CT · {step_mm:g} mm ray step · {expected.shape[1]}×{expected.shape[2]} detector\n"
        f"Relative L2 error {relative:.4%} · max absolute error {limit:.6f}"
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def stepping_drift(projector, poses, intrinsics):
    """Measure repeated float32 addition versus vectorized sample positions."""
    source, rays = projector._rays(poses, intrinsics)
    source_index = (source - projector.origin_lps) @ projector.world_to_index.T
    direction_index = rays @ projector.world_to_index.T
    entry, length = projector._ray_bounds(source_index, direction_index)
    longest = length.flatten().argmax()
    start = np.float32(entry.flatten()[longest].item())
    samples = int(torch.ceil(length.flatten()[longest] / projector.step_mm).item())
    step = np.float32(projector.step_mm)
    repeated = start
    for _ in range(samples - 1):
        repeated = np.float32(repeated + step)
    vectorized = np.float32(start + np.float32(samples - 1) * step)
    return {
        "samples_in_longest_ray": samples,
        "last_sample_position_difference_mm": float(repeated - vectorized),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_project_root / "examples/output/projector_nearest_validation",
    )
    parser.add_argument("--steps-mm", type=float, nargs="+", default=[1.0, 0.5, 0.1])
    parser.add_argument("--detector-scale", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    assert args.detector_scale > 0 and args.repeats > 0
    detector_shape = (64 * args.detector_scale, 80 * args.detector_scale)
    torch.set_num_threads(4)
    ct, _ = load_images(
        _project_root / "test/test_data/thorax/ct.mha",
        _project_root / "test/test_data/thorax/mask.mha",
        3.0,
    )
    mu = np.maximum((sitk.GetArrayFromImage(ct) + 1000) / 53220, 0)
    centre = ct.TransformContinuousIndexToPhysicalPoint(
        [(n - 1) / 2 for n in ct.GetSize()]
    )
    cameras = [
        CBCT(
            isocenter=geo.point(*centre),
            alpha=angle,
            beta=7,
            gamma=3,
            sensor_height=detector_shape[0],
            sensor_width=detector_shape[1],
            pixel_size=10 / args.detector_scale,
            source_to_detector_distance=1000,
            source_to_isocenter_vertical_distance=650,
            detector_offset_x=17,
            detector_offset_y=-11,
            rotate_camera_left=False,
        ).get_camera_projection()
        for angle in (0, 37, 90, 147)
    ]
    affine = np.eye(4)
    affine[:3, :3] = np.array(ct.GetDirection()).reshape(3, 3) @ np.diag(
        ct.GetSpacing()
    )
    affine[:3, 3] = ct.GetOrigin()
    legacy_volume = Volume(
        mu.transpose(2, 1, 0), anatomical_from_IJK=geo.FrameTransform(affine)
    )
    reference = torch.tensor(mu, device="cuda")[None, None]
    poses = reference.new_tensor(
        np.stack([camera.world_from_camera3d.data for camera in cameras])
    )
    intrinsics = reference.new_tensor(
        np.stack([camera.intrinsic.data for camera in cameras])
    )
    results = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(ct, str(args.output_dir / "ct_reference_resampled.mha"))

    for step_mm in args.steps_mm:
        print(f"Comparing fixed-step nearest sampling at {step_mm} mm ...", flush=True)
        with Projector(
            legacy_volume,
            camera_intrinsics=cameras[0].intrinsic,
            step=step_mm,
            source_to_detector_distance=1000,
        ) as cuda:
            expected = cuda.project(*cameras)
            cuda_timing = benchmark(lambda: cuda.project(*cameras), args.repeats)
        projector = TorchProjector(
            mu.shape,
            detector_shape,
            spacing_xyz=reference.new_tensor(ct.GetSpacing()),
            origin_lps=reference.new_tensor(ct.GetOrigin()),
            direction_lps=reference.new_tensor(ct.GetDirection()).reshape(3, 3),
            step_mm=step_mm,
            max_ray_length_mm=1000,
            ray_chunk_size=512,
            interpolation="nearest",
        )
        with torch.no_grad():

            def project():
                return projector(reference.expand(4, -1, -1, -1, -1), poses, intrinsics)

            actual = project()
            resident_timing = benchmark(project, args.repeats)
            host_timing = benchmark(lambda: project()[:, 0].cpu().numpy(), args.repeats)
            compiled_metrics = None
            if args.compile:
                print("Compiling the tensor projector ...", flush=True)
                compiled = torch.compile(projector, fullgraph=True)
                start = perf_counter()
                compiled_result = compiled(
                    reference.expand(4, -1, -1, -1, -1), poses, intrinsics
                )
                torch.cuda.synchronize()
                startup_seconds = perf_counter() - start

                def project_compiled():
                    return compiled(
                        reference.expand(4, -1, -1, -1, -1), poses, intrinsics
                    )

                compiled_array = compiled_result[:, 0].cpu().numpy()
                save_comparison(
                    expected,
                    compiled_array,
                    step_mm,
                    args.output_dir / f"comparison_compiled_{step_mm:g}mm.png",
                    compiled=True,
                )
                np.savez_compressed(
                    args.output_dir / f"comparison_compiled_{step_mm:g}mm.npz",
                    cuda=expected,
                    pytorch=compiled_array,
                    difference=compiled_array - expected,
                )
                compiled_metrics = {
                    "first_call_seconds": startup_seconds,
                    "resident": benchmark(project_compiled, args.repeats),
                    "host_output": benchmark(
                        lambda: project_compiled()[:, 0].cpu().numpy(), args.repeats
                    ),
                    "relative_l2_error_vs_cuda": float(
                        np.linalg.norm(compiled_array - expected)
                        / np.linalg.norm(expected)
                    ),
                    "max_absolute_error_vs_eager": float(
                        np.abs(compiled_array - actual[:, 0].cpu().numpy()).max()
                    ),
                }
        adapter_timings = {}
        for compile_adapter in [False, True] if args.compile else [False]:
            print(
                f"Timing simulation adapter (compile={compile_adapter}) ...", flush=True
            )
            with SimulationProjector(
                legacy_volume,
                camera_intrinsics=cameras[0].intrinsic,
                step=step_mm,
                source_to_detector_distance=1000,
                compile=compile_adapter,
            ) as simulation:
                output = simulation.project(*cameras)
                adapter_timings["compiled" if compile_adapter else "eager"] = {
                    **benchmark(lambda: simulation.project(*cameras), args.repeats),
                    "relative_l2_error_vs_cuda": float(
                        np.linalg.norm(output - expected) / np.linalg.norm(expected)
                    ),
                }
        difference = actual[:, 0].cpu().numpy() - expected
        metrics = {
            "step_mm": step_mm,
            "max_absolute_error": float(np.abs(difference).max()),
            "mean_absolute_error": float(np.abs(difference).mean()),
            "relative_l2_error": float(
                np.linalg.norm(difference) / np.linalg.norm(expected)
            ),
            "cuda_projection_max": float(expected.max()),
            "bitwise_equal": bool(np.array_equal(actual[:, 0].cpu().numpy(), expected)),
            "cuda_host_output": cuda_timing,
            "pytorch_resident": resident_timing,
            "pytorch_host_output": host_timing,
            "compiled": compiled_metrics,
            "simulation_adapter_host_output": adapter_timings,
            **stepping_drift(projector, poses, intrinsics),
        }
        results.append(metrics)
        np.savez_compressed(
            args.output_dir / f"comparison_{step_mm:g}mm.npz",
            cuda=expected,
            pytorch=actual[:, 0].cpu().numpy(),
            difference=difference,
        )
        save_comparison(
            expected,
            actual[:, 0].cpu().numpy(),
            step_mm,
            args.output_dir / f"comparison_{step_mm:g}mm.png",
        )
        print(json.dumps(metrics, indent=2), flush=True)

    # Only the actual nearest-gather computation is used below: no interpolation
    # surrogate and no manually supplied backward formula.
    pose = CameraPose(poses[:1])
    probe = reference.detach().clone().requires_grad_()
    target = torch.as_tensor(expected[:1, None], device="cuda")
    # A known pose perturbation creates a nonzero projection error to optimize.
    with torch.no_grad():
        pose.translation[:, 0] = 2.0
    projected = projector(probe, pose(), intrinsics[:1])
    loss = (projected - target).square().mean()
    loss.backward()
    gradient_report = {
        "projection_loss": loss.item(),
        "ct_gradient_norm": probe.grad.norm().item(),
        "rotation_gradient": None
        if pose.rotation.grad is None
        else pose.rotation.grad.tolist(),
        "translation_gradient": None
        if pose.translation.grad is None
        else pose.translation.grad.tolist(),
    }
    with torch.no_grad():
        baseline = projector(reference, pose(), intrinsics[:1])
        perturbations = []
        for delta_mm in (1e-5, 1e-3, 0.01, 0.1, 1.0):
            pose.translation[:, 0] += delta_mm
            shifted = projector(reference, pose(), intrinsics[:1])
            pose.translation[:, 0] -= delta_mm
            perturbations.append(
                {
                    "translation_mm": delta_mm,
                    "changed_pixels": int(torch.count_nonzero(shifted != baseline)),
                    "projection_rmse": (shifted - baseline)
                    .square()
                    .mean()
                    .sqrt()
                    .item(),
                }
            )
    gradient_report["finite_perturbations"] = perturbations
    # Pose-only optimization has no trainable CT to connect the graph.
    gradient_report["pose_only_output_requires_grad"] = projector(
        reference, pose(), intrinsics[:1]
    ).requires_grad
    print(json.dumps(gradient_report, indent=2), flush=True)
    report = {
        "volume_shape": list(mu.shape),
        "detector_shape": list(detector_shape),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "timing_scope": "Four views per call, synchronized wall time, three warmups. CT upload and construction excluded. CUDA includes geometry upload and NumPy output; PyTorch resident uses preloaded geometry, host_output adds NumPy copy. Forward only, no autograd.",
        "spacing_xyz_mm": list(ct.GetSpacing()),
        "origin_lps_mm": list(ct.GetOrigin()),
        "direction_lps": list(ct.GetDirection()),
        "world_from_camera": poses.cpu().tolist(),
        "intrinsics": intrinsics.cpu().tolist(),
        "ray_chunk_size": 512,
        "cuda_threads_per_axis": 16,
        "angles_degrees": [0, 37, 90, 147],
        "cuda_comparison": results,
        "nearest_gradients": gradient_report,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
