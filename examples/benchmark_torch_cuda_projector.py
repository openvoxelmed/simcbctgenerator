"""Benchmark the unchanged CUDA texture kernels through CuPy and PyTorch.

uv run --extra evaluation --extra cuda-projector python examples/benchmark_torch_cuda_projector.py
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cupy as cp
import numpy as np
import SimpleITK as sitk
import torch

from api_differentiable_motion_example import load_images
from validate_projector_nearest import benchmark, save_comparison
from simcbctgenerator.projector import CBCT, Volume, geo
from simcbctgenerator.projector.legacy import Projector as LegacyProjector
from simcbctgenerator.projector.torch_cuda import CudaProjector, prepare_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "examples/output/torch_cuda_forward"
    )
    parser.add_argument("--detector-scales", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--steps-mm", type=float, nargs="+", default=[0.1])
    parser.add_argument("--spacing-mm", type=float, default=3)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument(
        "--autograd",
        action="store_true",
        help="Also time forward with CT and camera gradients enabled",
    )
    args = parser.parse_args()
    assert args.repeats > 0 and min(args.detector_scales) > 0
    torch.set_num_threads(4)
    if args.spacing_mm == 0:
        ct = sitk.ReadImage(
            str(ROOT / "test/test_data/thorax/ct.mha"), sitk.sitkFloat32
        )
    else:
        assert args.spacing_mm > 0
        ct, _ = load_images(
            ROOT / "test/test_data/thorax/ct.mha",
            ROOT / "test/test_data/thorax/mask.mha",
            args.spacing_mm,
        )
    mu = np.maximum((sitk.GetArrayFromImage(ct) + 1000) / 53220, 0)
    affine = np.eye(4)
    affine[:3, :3] = np.array(ct.GetDirection()).reshape(3, 3) @ np.diag(
        ct.GetSpacing()
    )
    affine[:3, 3] = ct.GetOrigin()
    volume = Volume(
        mu.transpose(2, 1, 0), anatomical_from_IJK=geo.FrameTransform(affine)
    )
    tensor = torch.tensor(mu, device="cuda")
    cupy_volume = cp.from_dlpack(tensor)
    centre = ct.TransformContinuousIndexToPhysicalPoint(
        [(n - 1) / 2 for n in ct.GetSize()]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(ct, str(args.output_dir / "ct_reference_resampled.mha"))
    results = []
    start = perf_counter()
    native = CudaProjector(tensor)
    torch.cuda.synchronize()
    startup = perf_counter() - start
    print(f"PyTorch extension and texture startup: {startup:.2f} s", flush=True)
    for scale in args.detector_scales:
        shape = (64 * scale, 80 * scale)
        cameras = [
            CBCT(
                isocenter=geo.point(*centre),
                alpha=angle,
                beta=7,
                gamma=3,
                sensor_height=shape[0],
                sensor_width=shape[1],
                pixel_size=10 / scale,
                source_to_detector_distance=1000,
                source_to_isocenter_vertical_distance=650,
                detector_offset_x=17,
                detector_offset_y=-11,
                rotate_camera_left=False,
            ).get_camera_projection()
            for angle in (0, 37, 90, 147)
        ]
        geometry = [
            prepare_geometry(volume, camera, device=tensor.device) for camera in cameras
        ]
        for step in args.steps_mm:
            native.step = step
            print(f"Benchmarking {shape}, step {step} mm ...", flush=True)
            with LegacyProjector(
                volume,
                camera_intrinsics=cameras[0].intrinsic,
                step=step,
                source_to_detector_distance=1000,
            ) as legacy:
                expected = legacy.project(*cameras)

                def native_host():
                    return np.stack(
                        [
                            native.project(
                                prepare_geometry(volume, camera, device=tensor.device),
                                shape,
                            )
                            .cpu()
                            .numpy()
                            .copy()
                            for camera in cameras
                        ]
                    )

                def native_resident():
                    return [native.project(g, shape) for g in geometry]

                actual = native_host()
                np.testing.assert_array_equal(actual, expected)
                record = {
                    "detector_shape": shape,
                    "step_mm": step,
                    "bitwise_equal": np.array_equal(actual, expected),
                    "max_absolute_error": float(np.abs(actual - expected).max()),
                    "cupy_host_output": benchmark(
                        lambda: legacy.project(*cameras), args.repeats
                    ),
                    "torch_host_output": benchmark(native_host, args.repeats),
                    "torch_resident": benchmark(native_resident, args.repeats),
                    "cupy_texture_update": benchmark(
                        lambda: legacy.update_volume_textures(cupy_volume), args.repeats
                    ),
                    "torch_texture_update": benchmark(
                        lambda: native.update_volume(tensor), args.repeats
                    ),
                }

                def legacy_update_project():
                    legacy.update_volume_textures(cupy_volume)
                    return legacy.project(cameras[0])

                def native_update_project():
                    native.update_volume(tensor)
                    g = prepare_geometry(volume, cameras[0], device=tensor.device)
                    return native.project(g, shape).cpu().numpy().copy()

                record["cupy_update_and_one_view"] = benchmark(
                    legacy_update_project, args.repeats
                )
                record["torch_update_and_one_view"] = benchmark(
                    native_update_project, args.repeats
                )
                np.testing.assert_array_equal(
                    native_update_project(), legacy_update_project()
                )
            results.append(record)
            if args.autograd:
                differentiable = CudaProjector(
                    tensor.detach().requires_grad_(),
                    step=step,
                    pose_gradient="trilinear",
                )

                def autograd_host():
                    return np.stack(
                        [
                            differentiable.project(
                                prepare_geometry(
                                    volume, camera, device=tensor.device
                                ).requires_grad_(),
                                shape,
                            )
                            .detach()
                            .cpu()
                            .numpy()
                            .copy()
                            for camera in cameras
                        ]
                    )

                np.testing.assert_array_equal(autograd_host(), expected)
                record["torch_autograd_host_output"] = benchmark(
                    autograd_host, args.repeats
                )
            name = f"comparison_{shape[0]}x{shape[1]}_{step:g}mm"
            np.savez_compressed(
                args.output_dir / f"{name}.npz",
                cuda=expected,
                pytorch=actual,
                difference=actual - expected,
            )
            save_comparison(
                expected,
                actual,
                step,
                args.output_dir / f"{name}.png",
                new_label="PyTorch · original CUDA kernel",
            )
            print(json.dumps(record, indent=2), flush=True)
            report = {
                "gpu": torch.cuda.get_device_name(),
                "torch_version": torch.__version__,
                "cupy_version": cp.__version__,
                "volume_shape_zyx": mu.shape,
                "spacing_xyz_mm": ct.GetSpacing(),
                "startup_seconds": startup,
                "timing_scope": "Synchronized wall time, three warmups. Host-output calls project four views with per-view geometry upload and NumPy copy. Resident calls have preloaded geometry and GPU outputs. Update-and-one-view includes texture copy, geometry upload, and NumPy output. No backward. Startup excluded.",
                "results": results,
            }
            (args.output_dir / "report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
