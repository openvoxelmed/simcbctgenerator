"""Pelvis gradients, anchored fields, fixed anatomy, fitting and checkpoints."""
from dataclasses import replace
import math

import pytest
import torch

from simcbctgenerator.motion.differentiable import (
    DifferentiablePelvisMotion, FixedPelvisMotionGeometry, PelvisMotionInitialValues,
    MotionFitConfig, MotionLossWeights, anatomical_region_masks,
    fit_patient_motion, load_motion_checkpoint, save_motion_checkpoint,
)


def geometry(shape=(4, 5, 6)):
    z, y, x = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing='ij')
    return FixedPelvisMotionGeometry(
        motion_basis=torch.stack((0.2 + 0.04*x, 0.7 + 0.05*y, 0.3 + 0.03*z), -1),
        surrogate_signed_distance=25*x,
        no_deformation_signed_distance=20*y - 15,
        spacing_xyz=torch.tensor([2., 2., 3.]), direction_lps=torch.eye(3),
    )


def test_reference_anchor_and_fixed_anatomy():
    model = DifferentiablePelvisMotion(geometry())
    assert torch.count_nonzero(model(0.5)) == 0
    assert model(torch.tensor([0.1, 0.2])).shape == (2, 4, 5, 6, 3)
    field = model(0.25)
    fixed = model.no_deformation_signed_distance >= 0
    assert fixed.any() and torch.count_nonzero(field[fixed]) == 0
    assert field[~fixed].abs().max() > 0
    assert set(anatomical_region_masks(model)) == {'whole_surrogate', 'shell', 'core', 'fixed'}


def test_every_parameter_gradient_matches_finite_difference():
    model = DifferentiablePelvisMotion(geometry()).double()
    phase = torch.tensor([0.13, 0.29, 0.68, 0.82], dtype=torch.float64, requires_grad=True)
    weights = torch.randn(model(phase).shape, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    loss = (model(phase) * weights).sum()
    loss.backward()
    assert torch.isfinite(phase.grad).all() and phase.grad.abs().max() > 0
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs() > 1e-8, name
        original = parameter.detach().clone()
        with torch.no_grad():
            parameter.copy_(original + 1e-5)
            high = (model(phase) * weights).sum()
            parameter.copy_(original - 1e-5)
            low = (model(phase) * weights).sum()
            parameter.copy_(original)
        assert math.isclose(parameter.grad.item(), ((high-low)/2e-5).item(), rel_tol=2e-4, abs_tol=1e-5), name


def test_warp_direction_and_volume_gradient():
    g = geometry((3, 4, 9))
    basis = torch.zeros_like(g.motion_basis)
    basis[..., 0] = 1
    g = replace(g, motion_basis=basis, surrogate_signed_distance=torch.full((3,4,9), 100.),
                no_deformation_signed_distance=torch.full((3,4,9), -100.))
    model = DifferentiablePelvisMotion(g).double()
    volume = torch.arange(9, dtype=torch.float64).reshape(1,1,1,1,9).expand(1,1,3,4,9).clone().requires_grad_()
    moving = model.warp(volume, [0.25, 0.5])
    shift = model(0.25)[0,0,0,0] / model.spacing_xyz[0]
    torch.testing.assert_close(moving[0,...,3:-1], volume[0,...,3:-1] - shift)
    torch.testing.assert_close(moving[1], volume[0])
    moving[0,...,3:-1].sum().backward()
    assert model.raw_lr_amplitude.grad < 0
    assert volume.grad.abs().sum() > 0


def test_shared_fit_recovers_amplitude_and_checkpoint(tmp_path):
    g = geometry()
    known = DifferentiablePelvisMotion(g, initial=PelvisMotionInitialValues(ap_amplitude_mm=4.0))
    fitted = DifferentiablePelvisMotion(g, initial=PelvisMotionInitialValues(ap_amplitude_mm=1.0))
    for name, parameter in fitted.named_parameters():
        parameter.requires_grad_(name == 'raw_ap_amplitude')
    phases = torch.tensor([0.1, 0.25, 0.65, 0.85])
    config = MotionFitConfig(adam_steps_per_stage=(20,0,0), adam_learning_rate=0.1,
                            lbfgs_steps=25, weights=MotionLossWeights(
                                vector=1, region=0, jacobian=0, smoothness=0, folding=0, prior=0))
    result = fit_patient_motion(fitted, phases, known(phases), config=config)
    assert result.physical_parameters['ap_amplitude_mm'] == pytest.approx(4, abs=0.02)
    path = tmp_path / 'pelvis.pt'
    save_motion_checkpoint(path, fitted, result)
    restored = DifferentiablePelvisMotion(g)
    load_motion_checkpoint(path, restored)
    torch.testing.assert_close(restored(phases), fitted(phases), rtol=0, atol=0)
    with pytest.raises(ValueError, match='checkpoint settings'):
        load_motion_checkpoint(path, DifferentiablePelvisMotion(g, reference_phase=0.2))


def test_fixed_inputs_detached_and_bad_inputs_rejected():
    g = geometry()
    upstream = g.motion_basis.clone().requires_grad_()
    model = DifferentiablePelvisMotion(replace(g, motion_basis=upstream * 2))
    for _ in range(2):
        model.zero_grad()
        model(0.25).square().sum().backward()
    assert upstream.grad is None
    with pytest.raises(ValueError, match='finite'):
        PelvisMotionInitialValues(ap_amplitude_mm=float('nan'))
    with pytest.raises(ValueError, match='phases'):
        model(torch.empty(0))
    with pytest.raises(ValueError, match='physical lattice'):
        import SimpleITK as sitk
        from simcbctgenerator.motion.differentiable import preprocess_pelvis_geometry
        a, b = sitk.Image([3]*3, sitk.sitkFloat32), sitk.Image([3]*3, sitk.sitkUInt8)
        b.SetOrigin([1,0,0])
        preprocess_pelvis_geometry(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_gpu_matches_cpu():
    model = DifferentiablePelvisMotion(geometry())
    expected = model(0.2).detach()
    model.cuda()
    torch.testing.assert_close(model(0.2).cpu(), expected)
    model(0.2).square().mean().backward()
    assert torch.isfinite(model.raw_ap_amplitude.grad)
