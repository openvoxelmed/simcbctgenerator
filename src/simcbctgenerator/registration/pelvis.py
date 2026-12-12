"""Optional pelvic CBCT to sCT inference for COBRA cavity blending."""

from itertools import product
import json

import numpy as np
import SimpleITK as sitk
import torch

MODEL = "zimmeryWo/simcbctgenerator-sct-model-PELVIS"
REVISION = "71e1d705c8c69d0d4da381b861519ed7d1c7a23a"


def _checkpoint():
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Install the pelvis extra with uv sync --extra pelvis"
        ) from exc
    from pathlib import Path

    def fetch(name):
        return Path(hf_hub_download(MODEL, "checkpoints/" + name, revision=REVISION))

    return fetch("model.pt"), json.loads(fetch("metadata.json").read_text())


@torch.inference_mode()
def pelvis_sct(cbct, device=None):
    """Predict HU on the original CBCT grid using the pinned pelvis checkpoint."""
    if cbct.GetDimension() != 3 or cbct.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a scalar 3D pelvic CBCT")
    path, metadata = _checkpoint()
    from scipy.ndimage import gaussian_filter

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.jit.load(str(path), map_location=device).eval()
    config = metadata["inference_config"]
    stats = metadata["normalization"]
    patch = np.array(config["patch_size"])
    image = sitk.DICOMOrient(cbct, "LPS")
    data = sitk.GetArrayFromImage(image).astype(np.float32)
    data = (data - stats["input"]["mean"]) / stats["input"]["std"]
    # Pad small volumes to a full network tile and remove the padding afterwards.
    shape = np.maximum(data.shape, patch)
    padded = np.pad(data, [(0, int(d)) for d in shape - data.shape])
    volume = torch.as_tensor(padded, device=device)
    output = torch.zeros_like(volume)
    total = torch.zeros_like(volume)
    kernel = np.zeros(patch)
    kernel[tuple(patch // 2)] = 1
    kernel = gaussian_filter(kernel, patch / 8, mode="constant")
    weights = torch.as_tensor(
        kernel / (kernel.max() / 10), dtype=torch.float32, device=device
    )
    counts = (
        np.ceil((shape - patch) / (patch * config["tile_step_size"])).astype(int) + 1
    )
    axes = [
        np.linspace(0, n, k).round().astype(int) for n, k in zip(shape - patch, counts)
    ]
    for start in product(*axes):
        roi = tuple(slice(i, i + n) for i, n in zip(start, patch))
        output[roi] += model(volume[roi][None, None])[0, 0] * weights
        total[roi] += weights
    hu = (output / total).cpu().numpy()[tuple(map(slice, data.shape))]
    prediction = sitk.GetImageFromArray(
        hu * stats["output"]["std"] + stats["output"]["mean"]
    )
    prediction.CopyInformation(image)
    return sitk.Resample(prediction, cbct, sitk.Transform(), sitk.sitkNearestNeighbor)
