"""Differentiable camera pose corrections.

Camera matrices map camera to world, in world/LPS millimetres.
"""

import torch
from torch import Tensor, nn


class CameraPose(nn.Module):
    """Six-parameter local correction to fixed camera-to-world transforms.

    Input and output have shape (V,4,4). Rotation is an axis-angle vector in
    radians, translation is in mm. Corrections act in the initial camera frame,
    rotating about the source. Input matrices must be proper rigid transforms.
    """

    def __init__(self, world_from_camera: Tensor) -> None:
        super().__init__()
        assert world_from_camera.ndim == 3 and world_from_camera.shape[1:] == (4, 4)
        self.register_buffer("base", world_from_camera.detach().clone())
        views = world_from_camera.shape[0]
        self.rotation = nn.Parameter(world_from_camera.new_zeros(views, 3))
        self.translation = nn.Parameter(world_from_camera.new_zeros(views, 3))

    def forward(self) -> Tensor:
        x, y, z = self.rotation.unbind(-1)
        zero = torch.zeros_like(x)
        row_x = torch.stack((zero, -z, y), dim=-1)
        row_y = torch.stack((z, zero, -x), dim=-1)
        row_z = torch.stack((-y, x, zero), dim=-1)
        skew = torch.stack((row_x, row_y, row_z), dim=-2)
        rotation = torch.linalg.matrix_exp(skew)

        upper = torch.cat((rotation, self.translation.unsqueeze(-1)), dim=-1)
        correction = torch.cat((upper, self.base[:, 3:4, :]), dim=-2)
        return self.base @ correction

