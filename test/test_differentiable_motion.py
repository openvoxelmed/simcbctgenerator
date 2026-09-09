"""Validation gates for the differentiable thorax/abdomen motion model."""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import replace

import pytest
import torch

from simcbctgenerator.motion.differentiable_motion import (
    DifferentiableThoraxAbdomenMotion,
    FixedMotionGeometry,
    MotionModelInitialValues,
    preprocess_fixed_geometry,
)
from simcbctgenerator.motion.field_operations import (
    compose_displacements,
    displacement_gradient,
    invert_displacement,
    jacobian_determinant,
    warp_volume,
)
from simcbctgenerator.motion.motion_fitting import (
    MotionFitConfig,
    MotionLossWeights,
    anatomical_region_masks,
    fit_patient_motion,
    load_motion_checkpoint,
    save_motion_checkpoint,
)
from simcbctgenerator.motion.motion_population import GaussianMotionPopulation


def _geometry(shape: tuple[int, int, int] = (5, 6, 7)) -> FixedMotionGeometry:
    depth, height, width = shape
    z = torch.linspace(-12, 12, depth)[:, None, None].expand(shape)
    x = torch.linspace(-1, 1, width)[None, None, :].expand(shape)
    lung_basis = torch.stack(
        (0.3 + 0.1 * x, -0.5 * torch.ones(shape), 0.8 + 0.1 * x), dim=-1
    )
    heart_basis = torch.stack(
        (0.2 * torch.ones(shape), 0.1 * torch.ones(shape), -0.1 * torch.ones(shape)),
        dim=-1,
    )
    abdomen_basis = torch.stack(
        (0.1 * torch.ones(shape), 0.8 * torch.ones(shape), 0.2 * torch.ones(shape)),
        dim=-1,
    )
    return FixedMotionGeometry(
        lung_basis=lung_basis,
        heart_basis=heart_basis,
        abdomen_basis=abdomen_basis,
        lung_signed_distance=torch.full(shape, 8.0),
        heart_signed_distance=torch.full(shape, 3.0),
        abdomen_signed_distance=torch.full(shape, 8.0),
        bone_signed_distance=torch.full(shape, -15.0),
        inferior_coordinate_mm=z,
        spacing_xyz=torch.tensor((1.2, 1.5, 2.0)),
        direction_lps=torch.eye(3),
    )


def test_pull_warp_component_order_units_and_sign() -> None:
    source = (
        torch.arange(5, dtype=torch.float32)
        .reshape(1, 1, 1, 1, 5)
        .expand(1, 1, 2, 3, 5)
    )
    displacement = torch.zeros(1, 2, 3, 5, 3)
    displacement[..., 0] = 2.0
    warped = warp_volume(source, displacement, (2.0, 3.0, 4.0), torch.eye(3))
    assert torch.equal(warped[..., :-1], source[..., 1:])
    assert torch.equal(warped[..., -1], source[..., -1])


def test_world_direction_is_respected_by_sampling() -> None:
    source = (
        torch.arange(5, dtype=torch.float32)
        .reshape(1, 1, 1, 1, 5)
        .expand(1, 1, 2, 3, 5)
    )
    direction = torch.tensor(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    displacement = torch.zeros(1, 2, 3, 5, 3)
    # One +x image-index step maps to +world-y under this direction matrix.
    displacement[..., 1] = 2.0
    warped = warp_volume(source, displacement, (2.0, 3.0, 4.0), direction)
    assert torch.equal(warped[..., :-1], source[..., 1:])


def test_composition_and_physical_jacobian() -> None:
    shape = (4, 5, 6)
    spacing = torch.tensor((1.3, 1.7, 2.1))
    direction = torch.tensor(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    first = torch.zeros(*shape, 3)
    second = torch.zeros_like(first)
    first[..., 0] = 1.3
    second[..., 1] = -0.7
    assert torch.allclose(
        compose_displacements(first, second, spacing, direction), first + second
    )

    z, y, x = torch.meshgrid(
        torch.arange(shape[0]),
        torch.arange(shape[1]),
        torch.arange(shape[2]),
        indexing="ij",
    )
    image_coordinates = torch.stack((x, y, z), dim=-1).float() * spacing
    world_coordinates = image_coordinates @ direction.T
    affine = torch.tensor(((0.04, 0.01, 0.0), (0.0, -0.03, 0.02), (0.01, 0.0, 0.05)))
    field = world_coordinates @ affine.T
    gradient = displacement_gradient(field, spacing, direction)
    assert torch.allclose(gradient, affine.expand_as(gradient), atol=2e-6)
    expected = torch.linalg.det(torch.eye(3) + affine)
    assert torch.allclose(
        jacobian_determinant(field, spacing, direction), expected, atol=2e-6
    )


def test_reference_field_is_exactly_zero_and_regions_are_available() -> None:
    model = DifferentiableThoraxAbdomenMotion(_geometry())
    assert torch.equal(
        model(torch.tensor(0.5)), torch.zeros_like(model(torch.tensor(0.5)))
    )
    regions = anatomical_region_masks(model, shell_width_mm=5, diaphragm_width_mm=8)
    assert set(regions) == {
        "whole_lung",
        "left_lung",
        "right_lung",
        "superior_third",
        "middle_third",
        "inferior_third",
        "diaphragm_band",
        "shell",
        "core",
    }
    assert all(mask.dtype == torch.bool for mask in regions.values())


def test_legacy_voxel_fields_are_converted_with_explicit_amplitude() -> None:
    shape = (2, 2, 2)
    legacy = torch.zeros(*shape, 3)
    legacy[..., 0] = 2.0
    geometry = FixedMotionGeometry.from_legacy_voxel_bases(
        lung_basis=legacy,
        heart_basis=legacy,
        abdomen_basis=legacy,
        lung_reference_amplitude_mm=4.0,
        heart_reference_amplitude_mm=4.0,
        abdomen_reference_amplitude_mm=4.0,
        spacing_xyz=torch.tensor((2.0, 1.0, 1.0)),
        direction_lps=torch.eye(3),
        lung_signed_distance=torch.ones(shape),
        heart_signed_distance=torch.ones(shape),
        abdomen_signed_distance=torch.ones(shape),
        bone_signed_distance=-torch.ones(shape),
        inferior_coordinate_mm=torch.zeros(shape),
    )
    assert torch.allclose(geometry.lung_basis[..., 0], torch.ones(shape))


def test_fixed_geometry_preprocessing_uses_physical_mask_metadata() -> None:
    import SimpleITK as sitk

    volume = sitk.Image((4, 4, 4), sitk.sitkFloat32)
    volume.SetSpacing((1.0, 1.5, 2.0))
    arrays = {}
    for name, z_index in {
        "lung": 3,
        "spine": 2,
        "heart": 3,
        "aorta": 2,
        "bowel": 0,
    }.items():
        array = torch.zeros(4, 4, 4, dtype=torch.uint8)
        array[z_index, 1:3, 1:3] = 1
        image = sitk.GetImageFromArray(array.numpy())
        image.CopyInformation(volume)
        arrays[name] = image
    bases = torch.zeros(4, 4, 4, 3)
    geometry = preprocess_fixed_geometry(
        volume,
        arrays,
        lung_basis=bases,
        heart_basis=bases,
        abdomen_basis=bases,
    )
    assert geometry.spatial_shape == (4, 4, 4)
    assert geometry.lung_signed_distance[3, 1, 1] >= 0
    assert geometry.lung_signed_distance[0, 0, 0] < 0
    assert (
        geometry.inferior_coordinate_mm[0].mean()
        > geometry.inferior_coordinate_mm[3].mean()
    )


def test_thorax_preprocessing_does_not_require_bowel() -> None:
    import SimpleITK as sitk

    volume = sitk.Image((4, 4, 4), sitk.sitkFloat32)
    mask = sitk.Image((4, 4, 4), sitk.sitkUInt8)
    mask[1, 1, 1] = 1
    masks = {name: mask for name in ("lung", "heart", "aorta", "spine")}
    basis = torch.zeros(4, 4, 4, 3)
    geometry = preprocess_fixed_geometry(
        volume, masks, lung_basis=basis, heart_basis=basis
    )
    assert torch.count_nonzero(geometry.abdomen_basis) == 0
    assert torch.all(geometry.abdomen_signed_distance < 0)


def test_autograd_matches_finite_difference_for_every_continuous_parameter() -> None:
    torch.manual_seed(3)
    model = DifferentiableThoraxAbdomenMotion(_geometry(shape=(3, 4, 5))).double()
    phases = torch.tensor((0.08, 0.27, 0.71, 0.91), dtype=torch.float64)
    weights = torch.randn_like(model(phases))
    loss = (model(phases) * weights).mean()
    loss.backward()

    epsilon = 1e-5
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        flat_parameter = parameter.reshape(-1)
        flat_gradient = parameter.grad.reshape(-1)
        for index in range(flat_parameter.numel()):
            original = float(flat_parameter[index].detach())
            with torch.no_grad():
                flat_parameter[index] = original + epsilon
                high = float((model(phases) * weights).mean())
                flat_parameter[index] = original - epsilon
                low = float((model(phases) * weights).mean())
                flat_parameter[index] = original
            finite_difference = (high - low) / (2 * epsilon)
            assert math.isclose(
                float(flat_gradient[index]),
                finite_difference,
                rel_tol=3e-3,
                abs_tol=3e-5,
            ), f"gradient mismatch for {name}[{index}]"


def test_synthetic_si_amplitude_recovery_without_folding(tmp_path) -> None:
    geometry = _geometry(shape=(4, 4, 4))
    target_model = DifferentiableThoraxAbdomenMotion(
        geometry,
        initial=MotionModelInitialValues(si_amplitude_mm=7.0),
        enable_heart=False,
    )
    fitted_model = DifferentiableThoraxAbdomenMotion(
        geometry,
        initial=MotionModelInitialValues(si_amplitude_mm=3.0),
        enable_heart=False,
    )
    for name, parameter in target_model.named_parameters():
        if name != "raw_si_amplitude":
            parameter.requires_grad_(False)
    for name, parameter in fitted_model.named_parameters():
        if name != "raw_si_amplitude":
            parameter.requires_grad_(False)
    phases = torch.tensor((0.0, 0.2, 0.4, 0.6, 0.8))
    with torch.no_grad():
        targets = target_model(phases)
    config = MotionFitConfig(
        adam_steps_per_stage=(20, 0, 0),
        adam_learning_rate=0.1,
        lbfgs_steps=20,
        weights=MotionLossWeights(
            vector=1.0, region=0.0, jacobian=0.0, smoothness=0.0, folding=0.0, prior=0.0
        ),
    )
    result = fit_patient_motion(fitted_model, phases, targets, config=config)
    recovered = float(result.physical_parameters["si_amplitude_mm"])
    assert recovered == pytest.approx(7.0, abs=0.05)
    determinants = jacobian_determinant(
        result.predicted_fields, fitted_model.spacing_xyz, fitted_model.direction_lps
    )
    assert determinants.min() > 0
    checkpoint = tmp_path / "motion.pt"
    save_motion_checkpoint(
        checkpoint, fitted_model, result, metadata={"patient": "synthetic"}
    )
    restored_model = DifferentiableThoraxAbdomenMotion(geometry, enable_heart=False)
    payload = load_motion_checkpoint(checkpoint, restored_model)
    assert payload["metadata"] == {"patient": "synthetic"}
    assert torch.equal(restored_model(phases), fitted_model(phases))


def test_population_preserves_correlation_bounds_and_round_trips(tmp_path) -> None:
    records = [
        {"si_amplitude_mm": float(value), "abdomen_phase_cycles": float(value) / 100}
        for value in (4, 6, 8, 10)
    ]
    population = GaussianMotionPopulation.fit(
        records,
        physical_bounds={
            "si_amplitude_mm": (2, 12),
            "abdomen_phase_cycles": (-0.2, 0.2),
        },
    )
    samples = population.sample(1000, generator=torch.Generator().manual_seed(4))
    si_index = population.parameter_names.index("si_amplitude_mm")
    phase_index = population.parameter_names.index("abdomen_phase_cycles")
    assert torch.corrcoef(samples[:, (si_index, phase_index)].T)[0, 1] > 0.95
    assert samples[:, si_index].min() >= 2
    assert samples[:, si_index].max() <= 12
    path = tmp_path / "population.json"
    population.save_json(path)
    restored = GaussianMotionPopulation.load_json(path)
    assert restored.parameter_names == population.parameter_names
    assert torch.equal(restored.mean, population.mean)


def test_pytorch_resampler_matches_legacy_cuda_when_available() -> None:
    cupy = pytest.importorskip("cupy")
    if cupy.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("CUDA device is unavailable")
    import numpy as np

    from simcbctgenerator.motion.apply_motion_field import ApplyMotionField

    rng = np.random.default_rng(7)
    volume = rng.normal(size=(5, 6, 7)).astype(np.float32)
    field = np.zeros((5, 6, 7, 3), dtype=np.float32)
    field[..., 0] = 0.25
    # CUDA texture interpolation quantizes fractional coordinates to 1/256.
    # Use exactly representable offsets to test convention parity separately
    # from that implementation-specific precision limit.
    field[..., 1] = -0.125
    legacy = ApplyMotionField(volume)
    try:
        legacy.setMotionField(field)
        legacy.resampleVolume()
        cuda_result = legacy.getResampledVolumeAsArray()
    finally:
        legacy.free()
    torch_result = warp_volume(
        torch.from_numpy(volume)[None, None],
        torch.from_numpy(field)[None],
        (1.0, 1.0, 1.0),
        torch.eye(3),
    )[0, 0]
    assert np.allclose(torch_result.numpy(), cuda_result, atol=2e-5)


def test_public_motion_import_does_not_load_simulation_dependencies() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from simcbctgenerator.motion.differentiable import DifferentiableThoraxAbdomenMotion
assert not {'cupy', 'itk', 'SimpleITK'} & sys.modules.keys()
""",
        ],
        check=True,
    )


def test_inverse_spatially_varying_field_and_gradient() -> None:
    x = torch.arange(9, dtype=torch.float64).reshape(1, 1, 9)
    basis = torch.zeros(2, 3, 9, 3, dtype=torch.float64)
    basis[..., 0] = x
    scale = torch.tensor(0.15, dtype=torch.float64, requires_grad=True)
    forward = scale * basis
    inverse = invert_displacement(forward, (1, 1, 1), torch.eye(3), iterations=20)
    expected = -scale / (1 + scale) * basis
    assert torch.allclose(inverse, expected, atol=1e-10)
    assert torch.allclose(
        compose_displacements(inverse, forward, (1, 1, 1), torch.eye(3)),
        torch.zeros_like(forward),
        atol=1e-10,
    )
    derivative = torch.autograd.grad(inverse[..., 0].sum(), scale)[0]
    assert torch.allclose(derivative, -basis[..., 0].sum() / (1 + scale).square())


def test_model_warp_translation_sign_batch_and_amplitude_gradient() -> None:
    geometry = _geometry((3, 4, 9))
    basis = torch.zeros_like(geometry.lung_basis)
    basis[..., 0] = 1
    geometry = replace(
        geometry,
        lung_basis=basis,
        heart_basis=torch.zeros_like(basis),
        abdomen_basis=torch.zeros_like(basis),
        inferior_coordinate_mm=torch.full((3, 4, 9), -100.0),
    )
    model = DifferentiableThoraxAbdomenMotion(geometry, enable_heart=False).double()
    source = (
        torch.arange(9, dtype=torch.float64)
        .reshape(1, 1, 1, 1, 9)
        .expand(1, 1, 3, 4, 9)
    )
    phases = torch.tensor([0.25, 0.5], dtype=torch.float64)
    warped = model.warp(source, phases)
    assert warped.shape == (2, 1, 3, 4, 9)
    assert torch.allclose(warped[1], source[0])
    shift = model(phases)[0, 0, 0, 0, 0] / model.spacing_xyz[0]
    assert torch.allclose(warped[0, ..., 3:-1], source[0, ..., 3:-1] - shift)
    loss = warped[0, ..., 3:-1].mean()
    loss.backward()
    analytic = model.raw_lr_amplitude.grad.clone()
    original = model.raw_lr_amplitude.detach().clone()
    epsilon = 1e-5
    with torch.no_grad():
        model.raw_lr_amplitude.copy_(original + epsilon)
        high = model.warp(source, phases)[0, ..., 3:-1].mean()
        model.raw_lr_amplitude.copy_(original - epsilon)
        low = model.warp(source, phases)[0, ..., 3:-1].mean()
        model.raw_lr_amplitude.copy_(original)
    assert analytic.abs() > 0
    assert torch.allclose(analytic, (high - low) / (2 * epsilon), atol=1e-6)


def test_fixed_geometry_does_not_retain_autograd_graph() -> None:
    geometry = _geometry((2, 3, 4))
    upstream = torch.ones_like(geometry.lung_basis, requires_grad=True)
    model = DifferentiableThoraxAbdomenMotion(
        replace(geometry, lung_basis=upstream * 2)
    )
    for _ in range(2):
        model.zero_grad()
        model(0.2).square().mean().backward()
    assert upstream.grad is None
    assert all(not buffer.requires_grad for buffer in model.buffers())


@pytest.mark.parametrize(
    "settings",
    [{"reference_phase": 0.2}, {"enable_heart": False}, {"enable_abdomen": False}],
)
def test_checkpoint_rejects_incompatible_behavior(tmp_path, settings) -> None:
    geometry = _geometry((2, 3, 4))
    model = DifferentiableThoraxAbdomenMotion(geometry, **settings)
    phases = torch.tensor([0.2, 0.7])
    result = fit_patient_motion(
        model,
        phases,
        model(phases),
        config=MotionFitConfig(adam_steps_per_stage=(0, 0, 0), lbfgs_steps=0),
    )
    path = tmp_path / "motion.pt"
    save_motion_checkpoint(path, model, result)
    with pytest.raises(ValueError, match="checkpoint settings"):
        load_motion_checkpoint(path, DifferentiableThoraxAbdomenMotion(geometry))
    restored = DifferentiableThoraxAbdomenMotion(geometry, **settings)
    load_motion_checkpoint(path, restored)
    assert torch.equal(restored(phases), model(phases))


def test_fitting_detaches_generated_targets() -> None:
    model = DifferentiableThoraxAbdomenMotion(_geometry((2, 3, 4)))
    phases = torch.tensor([0.2, 0.7], requires_grad=True)
    targets = model(phases)
    result = fit_patient_motion(
        model,
        phases,
        targets,
        config=MotionFitConfig(adam_steps_per_stage=(2, 0, 0), lbfgs_steps=0),
    )
    assert len(result.losses) == 2
    assert phases.grad is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_invalid_initial_amplitude_is_rejected(value) -> None:
    with pytest.raises(ValueError, match="si_amplitude_mm"):
        MotionModelInitialValues(si_amplitude_mm=value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_geometry_on_cuda_and_cpu_have_matching_outputs() -> None:
    geometry = _geometry((2, 3, 4))
    gpu_geometry = replace(
        geometry, **{name: value.cuda() for name, value in vars(geometry).items()}
    )
    cpu_model = DifferentiableThoraxAbdomenMotion(geometry)
    gpu_model = DifferentiableThoraxAbdomenMotion(gpu_geometry)
    assert torch.allclose(cpu_model(0.2), gpu_model(0.2).cpu(), atol=1e-5)
    gpu_model(0.2).square().mean().backward()


def test_thorax_only_mode_ignores_abdominal_geometry_and_freezes_parameters() -> None:
    geometry = _geometry((2, 3, 4))
    changed_geometry = replace(
        geometry,
        inferior_coordinate_mm=geometry.inferior_coordinate_mm + 1000,
        abdomen_basis=geometry.abdomen_basis * 100,
    )
    model = DifferentiableThoraxAbdomenMotion(geometry, enable_abdomen=False)
    other = DifferentiableThoraxAbdomenMotion(changed_geometry, enable_abdomen=False)
    assert torch.equal(model(0.25), other(0.25))
    assert torch.count_nonzero(model.spatial_bases()["abdomen"]) == 0
    model(0.25).square().mean().backward()
    for name, parameter in model.named_parameters():
        if "abdomen" in name or "transition" in name:
            assert not parameter.requires_grad
            assert parameter.grad is None
    assert model.raw_si_amplitude.grad.abs() > 0
