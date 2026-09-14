"""Fit pelvic motion amplitude from controlled native CUDA projections.

Uses a supplied pelvic CT and bowel surrogate (or automatic segmentation).
Measured CBCT projections are not used in this controlled gradient validation.
"""

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import SimpleITK as sitk
import torch

from api_differentiable_projector_example import camera_geometry, fit
from simcbctgenerator.motion.differentiable import (
    DifferentiablePelvisMotion, PelvisMotionInitialValues, preprocess_pelvis_geometry,
    jacobian_determinant, compose_displacements, invert_displacement,
)
from simcbctgenerator.projector import Volume, attenuation_from_hu
from simcbctgenerator.projector.torch_cuda import CudaProjector, prepare_differentiable_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ct', type=Path, required=True)
    parser.add_argument('--surrogate', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'examples/output/pelvis_motion_fit')
    parser.add_argument('--spacing-mm', type=float, default=6.0)
    parser.add_argument('--steps', type=int, default=120)
    args = parser.parse_args()
    if args.spacing_mm <= 0 or args.steps < 1:
        parser.error('spacing and steps must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA access is required')
    torch.set_num_threads(4)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    ct = sitk.ReadImage(str(args.ct), sitk.sitkFloat32)
    size = [round((n-1)*s/args.spacing_mm)+1 for n,s in zip(ct.GetSize(),ct.GetSpacing(),strict=True)]
    ct = sitk.Resample(ct, size, sitk.Transform(), sitk.sitkLinear, ct.GetOrigin(),
                       (args.spacing_mm,)*3, ct.GetDirection(), -1000, sitk.sitkFloat32)
    surrogate_path = args.surrogate or output / 'surrogate.mha'
    if surrogate_path.exists():
        surrogate = sitk.ReadImage(str(surrogate_path))
        surrogate = sitk.Resample(surrogate, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    elif args.surrogate:
        raise FileNotFoundError(args.surrogate)
    else:
        from simcbctgenerator.organ_mask_generator import OrganMaskGenerator
        print('Segmenting the bowel surrogate on GPU...', flush=True)
        surrogate, _ = OrganMaskGenerator(fast_mode=True, device='gpu').generate_motion_surrogate_mask(ct, 'PELVIS')
    sitk.WriteImage(surrogate, str(output / 'surrogate.mha'), useCompression=True)
    print('Preparing fixed pelvis geometry with the legacy CUDA pipeline...', flush=True)
    geometry = preprocess_pelvis_geometry(ct, surrogate)
    known = DifferentiablePelvisMotion(geometry, initial=PelvisMotionInitialValues(
        lr_amplitude_mm=2, ap_amplitude_mm=3, si_amplitude_mm=2,
    )).cuda()
    fitted = copy.deepcopy(known)
    for name, parameter in fitted.named_parameters():
        parameter.requires_grad_(name == 'raw_ap_amplitude')
    with torch.no_grad():
        fitted.raw_ap_amplitude.copy_(torch.log(torch.expm1(fitted.raw_ap_amplitude.new_tensor(1.0-1e-4))))
    reference = attenuation_from_hu(torch.from_numpy(sitk.GetArrayFromImage(ct)).cuda())[None, None]
    poses, intrinsics = camera_geometry(ct, 64, 'cuda')
    volume_geometry = Volume.from_sitk(ct, reference[0,0].cpu().numpy())
    packed = [prepare_differentiable_geometry(volume_geometry, p, k) for p,k in zip(poses,intrinsics,strict=True)]
    native = CudaProjector(reference[0,0], step=1.0, max_ray_length_mm=1600)
    phases = [0.15, 0.3, 0.7, 0.85]

    def render(model):
        views = []
        for phase in phases:
            moving = model.warp(reference, phase, padding_mode='zeros')[0,0].contiguous()
            native.update_volume(moving)
            views.extend(native.project(g, (64,64)) for g in packed)
        return torch.stack(views)

    with torch.no_grad():
        target = render(known)
        initial = render(fitted)
    optimizer = torch.optim.Adam([fitted.raw_ap_amplitude], lr=0.08)
    final, losses = fit(optimizer, lambda: render(fitted), target, args.steps, 'pelvis AP')
    diagnostics = []
    with torch.no_grad():
        for phase in phases:
            field = fitted(phase)
            inverse = invert_displacement(field, fitted.spacing_xyz, fitted.direction_lps)
            residual = compose_displacements(inverse, field, fitted.spacing_xyz, fitted.direction_lps)
            diagnostics.append(dict(phase=phase,
                min_jacobian=float(jacobian_determinant(field, fitted.spacing_xyz, fitted.direction_lps).min()),
                inverse_rms_mm=float(residual.square().sum(-1).mean().sqrt())))
        moving = fitted.warp(reference, 0.3, padding_mode='zeros')[0,0]
        for name, value in [('reference_mu', reference[0,0]), ('moving_mu', moving), ('forward_field', fitted(0.3))]:
            image = sitk.GetImageFromArray(value.cpu().numpy(), isVector=value.ndim==4)
            image.CopyInformation(ct)
            sitk.WriteImage(image, str(output / f'{name}.mha'), useCompression=True)
    np.savez_compressed(output / 'projection_fit.npz', target=target.cpu().numpy(),
                        initial=initial.cpu().numpy(), fitted=final.cpu().numpy(), phases=phases)
    torch.save(fitted.state_dict(), output / 'pelvis_model.pt')
    report = dict(experiment='Controlled synthetic projections from pelvic CT; no measured-projection fitting',
                  ct=str(args.ct), spacing_mm=args.spacing_mm, shape_zyx=list(reference.shape[2:]),
                  gpu=torch.cuda.get_device_name(), target_ap_mm=3.0, initial_ap_mm=1.0,
                  fitted_ap_mm=float(fitted.physical_parameters()['ap_amplitude_mm'].detach()),
                  loss_history=losses, diagnostics=diagnostics)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'loss_history'},indent=2), flush=True)


if __name__ == '__main__':
    main()
