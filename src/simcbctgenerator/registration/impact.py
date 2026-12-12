"""ITKImpact dense registration. Also runs under an isolated Torch interpreter."""

import sys


def register(
    fixed_path,
    moving_path,
    model_path,
    field_path,
    device,
    spacing,
    regularization=1.25,
):
    import torch
    import itk

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("IMPACT requires CUDA-enabled Torch for device=cuda")
    fixed = itk.imread(str(fixed_path), itk.F)
    moving = itk.imread(str(moving_path), itk.F)
    model = itk.ImpactModelConfiguration(
        str(model_path), 3, 1, [0] * 3, [float(spacing)] * 3, [0] * 3, [True], False
    )
    coarse = itk.ImpactCoarseRegistration[type(fixed), type(moving)].New()
    fine = itk.ImpactFineRegistration[type(fixed), type(moving)].New()
    for stage in (coarse, fine):
        stage.SetFixedImage(fixed)
        stage.SetMovingImage(moving)
        stage.AddModelConfiguration(model)
        stage.SetDevice(device)
        if stage is fine:
            stage.SetRegularizationWeight(float(regularization))
            stage.SetInitialDisplacementField(coarse.GetOutput())
        stage.Update()
    itk.imwrite(fine.GetOutput(), str(field_path))


if __name__ == "__main__":
    register(*sys.argv[1:])
