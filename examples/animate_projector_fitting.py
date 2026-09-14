"""Animate a large camera-pose correction using one lateral projection."""

import json
import numpy as np
import torch

from projector_animation_scene import arguments, load_scene, animate
from simcbctgenerator.projector import CameraPose


def main():
    args = arguments(__doc__, "animated_projector_fitting", 350)
    ct, masks, hu, fitter, reference, vertices, faces = load_scene(args)
    with torch.no_grad():
        target = fitter.project(fitter.attenuation, reference)
    pose = CameraPose(reference)
    with torch.no_grad():
        pose.translation[:] = pose.translation.new_tensor([45, -35, 25])
        pose.rotation[:] = pose.rotation.new_tensor([0.12, -0.15, 0.08])
    optimizer = torch.optim.Adam(
        [
            {"params": [pose.rotation], "lr": 0.004},
            {"params": [pose.translation], "lr": 0.4},
        ]
    )
    indices = set(np.unique(np.linspace(0, args.steps, args.frames).astype(int)))
    losses, cameras, predictions = [], [], []
    for iteration in range(args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(iteration < args.steps):
            camera = pose()
            projection = fitter.project(fitter.attenuation, camera)
            loss = (projection - target).square().mean()
        losses.append(loss.item())
        if iteration in indices:
            cameras.append(camera[0].detach().cpu().numpy())
            predictions.append(projection[0].detach().cpu().numpy())
        if iteration < args.steps:
            loss.backward()
            optimizer.step()
    reference = reference[0].cpu().numpy()
    target = target[0].cpu().numpy()
    np.savez_compressed(
        args.output_dir / "optimization.npz",
        losses=losses,
        cameras=cameras,
        projections=predictions,
        target=target,
        iterations=sorted(indices),
        reference_camera=reference,
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(
            {
                "initial_mse": losses[0],
                "final_mse": losses[-1],
                "initial_translation_mm": [45, -35, 25],
                "initial_rotation_radians": [0.12, -0.15, 0.08],
                "view": "lateral",
                "steps": args.steps,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Pose MSE {losses[0]:.6g} -> {losses[-1]:.6g}", flush=True)
    animate(
        args,
        losses=losses,
        projections=predictions,
        target=target,
        vertices=[vertices] * len(cameras),
        faces=faces,
        cameras=cameras,
        reference_camera=reference,
        intrinsics=fitter.intrinsics[0].cpu().numpy(),
        filename="camera_fitting.gif",
    )


if __name__ == "__main__":
    main()
