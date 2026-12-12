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


def mind_model():
    """Fetch the pinned MIND descriptor only for requested native registration."""
    from pathlib import Path

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError("Install the pelvis extra or pass --impact-model") from exc
    return Path(
        hf_hub_download(
            "VBoussot/impact-torchscript-models",
            "MIND/R1D2_3D.pt",
            revision="b0a0f9f4e75e9f768277e7e2bdcc79b08cb9fd0b",
        )
    )


if __name__ == "__main__":
    register(*sys.argv[1:])
