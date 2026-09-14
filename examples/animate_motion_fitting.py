"""Animate thorax motion fitting from a single lateral projection, with fixed camera."""

import copy
import json

import numpy as np
import torch
import torch.nn.functional as F

from projector_animation_scene import arguments, load_scene, animate
from api_differentiable_motion_example import prepare_model, save_image
from simcbctgenerator.motion.field_operations import (
    warp_volume,
    invert_displacement,
    jacobian_determinant,
)
from simcbctgenerator.projector import attenuation_from_hu


def set_amplitudes(model, values, tensor):
    for axis, value in zip(("lr", "ap", "si"), values):
        getattr(model, f"raw_{axis}_amplitude").copy_(
            torch.log(torch.expm1(tensor.new_tensor(value - 1e-4)))
        )


def main():
    args = arguments(__doc__, "animated_motion_fitting", 350)
    ct, masks, hu, fitter, camera, vertices, faces = load_scene(args)
    known = prepare_model(ct, masks, "cuda")
    with torch.no_grad():
        set_amplitudes(known, [5, 10, 25], hu)
    motion = copy.deepcopy(known)
    names = [f"raw_{axis}_amplitude" for axis in ("lr", "ap", "si")]
    for name, parameter in motion.named_parameters():
        parameter.requires_grad_(name in names)
    with torch.no_grad():
        set_amplitudes(motion, [0.3, 0.5, 1], hu)
    phase = 0.25
    # Four overlapping, smooth local deformations make the field asymmetric.
    # Their coefficients are fitted alongside the breathing amplitudes.
    z, y, x = torch.meshgrid(
        *(torch.linspace(-1, 1, n, device=hu.device) for n in hu.shape[2:]),
        indexing="ij",
    )
    centres = [
        (-0.35, -0.15, -0.35),
        (0.35, 0.1, 0.25),
        (-0.2, 0.2, 0.4),
        (0.3, -0.2, -0.4),
    ]
    directions = hu.new_tensor(
        [[0, 0.6, 0.8], [0, -0.8, 0.6], [0.3, 0, 0.95], [-0.3, 0.6, 0.74]]
    )
    directions = F.normalize(directions, dim=-1)
    bases = torch.stack(
        [
            torch.exp(
                -0.5
                * (
                    ((x - cx) / 0.32) ** 2
                    + ((y - cy) / 0.4) ** 2
                    + ((z - cz) / 0.38) ** 2
                )
            )[..., None]
            * direction
            for (cx, cy, cz), direction in zip(centres, directions)
        ]
    )
    target_coefficients = hu.new_tensor([9, -8, 11, -7])
    coefficients = torch.nn.Parameter(hu.new_tensor([-4, 3, -4, 3]))

    def forward_field(model, weights):
        field = model(phase) + torch.einsum("k,kdhwc->dhwc", weights, bases)
        # Smooth sharp model-mask transitions before using these larger motions.
        # Separable box filtering keeps the operation small and differentiable.
        radius = max(1, round(12 / args.spacing_mm))
        size = 2 * radius + 1
        field = field.movedim(-1, 0)[None]
        for kernel, padding in (
            ((1, 1, size), (radius, radius, 0, 0, 0, 0)),
            ((1, size, 1), (0, 0, radius, radius, 0, 0)),
            ((size, 1, 1), (0, 0, 0, 0, radius, radius)),
        ):
            field = F.avg_pool3d(
                F.pad(field, padding, mode="replicate"), kernel, stride=1
            )
        return field[0].movedim(0, -1)

    def deform_ct(field):
        pull = invert_displacement(field, motion.spacing_xyz, motion.direction_lps)
        return warp_volume(hu, pull, motion.spacing_xyz, motion.direction_lps)

    # Sample the same forward LPS-mm field at the reference lung vertices.
    inverse = np.linalg.inv(
        np.array(ct.GetDirection()).reshape(3, 3) @ np.diag(ct.GetSpacing())
    )
    index = (vertices - np.array(ct.GetOrigin())) @ inverse.T
    grid = hu.new_tensor(2 * index / (np.array(ct.GetSize()) - 1) - 1).reshape(
        1, 1, 1, -1, 3
    )

    def deformed_vertices(field):
        if field.ndim == 4:
            field = field[None]
        displacement = F.grid_sample(
            field.movedim(-1, 1), grid, align_corners=True, padding_mode="border"
        )
        return vertices + displacement[0, :, 0, 0].T.cpu().numpy()

    with torch.no_grad():
        target_field = forward_field(known, target_coefficients)
        moving_target = deform_ct(target_field)
        target = fitter.project(attenuation_from_hu(moving_target[0, 0]), camera)
        target_vertices = deformed_vertices(target_field)
    optimizer = torch.optim.Adam(
        [getattr(motion, name) for name in names] + [coefficients], lr=0.2
    )
    indices = set(np.unique(np.linspace(0, args.steps, args.frames).astype(int)))
    losses, predictions, meshes, amplitudes, local_weights = [], [], [], [], []
    for iteration in range(args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(iteration < args.steps):
            field = forward_field(motion, coefficients)
            moving = deform_ct(field)
            prediction = fitter.project(attenuation_from_hu(moving[0, 0]), camera)
            loss = (prediction - target).square().mean()
        losses.append(loss.item())
        if iteration in indices:
            with torch.no_grad():
                meshes.append(deformed_vertices(field))
                local_weights.append(coefficients.detach().cpu().numpy().copy())
                predictions.append(prediction[0].cpu().numpy())
                amplitudes.append(
                    [
                        motion.physical_parameters()[f"{axis}_amplitude_mm"].item()
                        for axis in ("lr", "ap", "si")
                    ]
                )
        if iteration < args.steps:
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        for name, data in (
            ("ct_deformed_target", moving_target[0, 0]),
            ("ct_deformed_fitted", moving[0, 0]),
            ("forward_field_fitted", field),
            ("forward_field_target", target_field),
            (
                "ct_target_in_reference_space",
                warp_volume(
                    moving_target,
                    field,
                    motion.spacing_xyz,
                    motion.direction_lps,
                )[0, 0],
            ),
        ):
            save_image(data, ct, args.output_dir / f"{name}.mha")
    target = target[0].cpu().numpy()
    camera = camera[0].cpu().numpy()
    np.savez_compressed(
        args.output_dir / "optimization.npz",
        losses=losses,
        projections=predictions,
        target=target,
        vertices=meshes,
        amplitudes_mm=amplitudes,
        local_weights_mm=local_weights,
        iterations=sorted(indices),
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(
            {
                "initial_mse": losses[0],
                "final_mse": losses[-1],
                "known_amplitudes_mm": [5, 10, 25],
                "fitted_amplitudes_mm": amplitudes[-1],
                "fit": "thorax amplitudes and four smooth local deformations; fixed lateral camera",
                "target_local_weights_mm": target_coefficients.tolist(),
                "fitted_local_weights_mm": coefficients.tolist(),
                "target_min_jacobian": jacobian_determinant(
                    target_field, motion.spacing_xyz, motion.direction_lps
                )
                .min()
                .item(),
                "fitted_min_jacobian": jacobian_determinant(
                    field.detach(), motion.spacing_xyz, motion.direction_lps
                )
                .min()
                .item(),
                "steps": args.steps,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Motion MSE {losses[0]:.6g} -> {losses[-1]:.6g}", flush=True)
    animate(
        args,
        losses=losses,
        projections=predictions,
        target=target,
        vertices=meshes,
        faces=faces,
        cameras=[camera] * len(meshes),
        reference_camera=camera,
        intrinsics=fitter.intrinsics[0].cpu().numpy(),
        filename="motion_fitting.gif",
        target_vertices=target_vertices,
    )


if __name__ == "__main__":
    main()
