"""deepinv physics for CBCT reconstruction with a known deformation over the scan."""

from collections.abc import Callable, Sequence

import deepinv as dinv
import numpy as np
import torch
import torch.nn.functional as F
from momo import warp_volume

from simcbctgenerator.projector.geometry import CameraIntrinsicTransform, CameraProjection
from simcbctgenerator.projector.nanodrr import NanoProjector


def line_integrals_from_frames(frames, open_beam, scatter=None):
    """Line integrals ``-log((frame - scatter) / open_beam)`` of flood-corrected detector frames.

    ``open_beam`` is the stored value of the unattenuated beam, e.g.
    ``drr.acquisition.open_beam_value(saturation_factor)``; ``scatter`` is an optional
    estimate in the same units, subtracted before the log.
    """
    frames = torch.as_tensor(np.asarray(frames, dtype=np.float32))
    if scatter is not None:
        frames = frames - torch.as_tensor(scatter, dtype=frames.dtype)
    return -torch.log(frames.clamp_min(1.0) / open_beam)


def unsaturated(frames, ceiling=65535):
    """``True`` where a detector frame is below its clipping value and so measures the line integral."""
    return torch.as_tensor(np.asarray(frames) < ceiling)


def bin_projections(y, factor):
    """Average ``factor x factor`` detector pixels of ``(B, 1, N, H, W)`` line integrals."""
    b, c, n, h, w = y.shape
    binned = F.avg_pool2d(y.reshape(b * c * n, 1, h, w), factor)
    return binned.reshape(b, c, n, *binned.shape[-2:])


def upsample(x, shape):
    """Trilinear upsampling of a ``(B, 1, D, H, W)`` volume to ``shape``, inverse to ``avg_pool3d``'s grid."""
    return F.interpolate(x, size=tuple(shape), mode="trilinear", align_corners=False)


def _binned_camera(camera, factor):
    k = camera.intrinsic
    intrinsic = CameraIntrinsicTransform(
        k.sensor_height // factor, k.sensor_width // factor,
        (k.pixel_size[0] * factor, k.pixel_size[1] * factor), k.source_to_detector_distance,
        fx=k.fx / factor, fy=k.fy / factor,
        detector_offset_x=k.detector_offset_x, detector_offset_y=k.detector_offset_y,
    )
    return CameraProjection(intrinsic, camera.extrinsic)


class MotionCBCT(dinv.physics.LinearPhysics):
    """Line integrals ``y_i = P_i W(t_i) x`` of a volume ``x`` in the reference motion state.

    ``x`` is a ``(B, 1, D, H, W)`` attenuation volume (mm^-1) on the projector's grid and
    ``y`` is ``(B, 1, N, H_det, W_det)``, one line-integral image per camera. ``motion(t)``
    returns the ``(D, H, W, 3)`` pull displacement in mm along the image axes (as momo's
    heuristic models do) that deforms the reference volume to time ``t``; ``times`` holds
    one time per camera. Cameras with the same time share one warp, so binning the times
    into motion states (e.g. breathing phases) trades accuracy for speed. Without
    ``motion`` this is the static CBCT operator.

    ``mask`` (``(N, H_det, W_det)``, e.g. from :func:`unsaturated`) zeroes detector pixels
    that carry no line integral, so the least-squares fit ignores them.

    Warp and projector are both linear in ``x``. The adjoint is their exact autograd
    transpose, accumulated one camera at a time to bound memory.
    """

    def __init__(
        self,
        projector: NanoProjector,
        cameras: Sequence,
        volume_shape: Sequence[int],
        *,
        motion: Callable[[float], torch.Tensor] | None = None,
        times: Sequence[float] | None = None,
        spacing: Sequence[float] | None = None,
        mask: torch.Tensor | None = None,
        **kwargs,
    ):
        super().__init__(img_size=(1, *volume_shape), **kwargs)
        if projector.spectrum is not None:
            raise ValueError("MotionCBCT needs a monochromatic (linear) projector")
        if motion is not None and (times is None or len(times) != len(cameras) or spacing is None):
            raise ValueError("motion needs one time per camera and the volume spacing")
        self.projector, self.cameras, self.motion = projector, list(cameras), motion
        self.volume_shape = tuple(volume_shape)
        if motion is not None:
            self.spacing = torch.tensor(spacing, dtype=torch.float32)
        times = np.zeros(len(self.cameras)) if motion is None else np.asarray(times, dtype=np.float64)
        self.times = times
        self.mask = None if mask is None else mask.to(projector.sdd.device, torch.float32)
        self.groups = [(float(t), np.flatnonzero(times == t).tolist()) for t in np.unique(times)]

    @classmethod
    def from_drr_generator(cls, drr, **kwargs):
        """Operator on ``drr``'s volume grid and cameras, with its own monochromatic projector.

        Call ``drr.convert_patient_volume`` and ``drr.set_projector`` first.
        """
        cameras = []
        for angle in drr.system_config.effective_angles:
            drr._move_to(angle)
            cameras.append(drr.cbct.get_camera_projection())
        projector = NanoProjector(torch.zeros_like(drr.density), drr.lps_from_ijk.data,
                                  sdd=drr.cbct.source_to_detector_distance, n_samples=drr.projector.n_samples)
        spacing = np.diag(np.asarray(drr.lps_from_ijk.data))[:3]
        return cls(projector, cameras, drr.density.shape, spacing=spacing.tolist(), **kwargs)

    def coarsen(self, volume_factor=(2, 2, 2), detector_factor=2, times=None):
        """The same operator on a coarser volume grid and a binned detector.

        ``volume_factor`` is per array axis (z, y, x). The coarse voxels are the averages of
        the fine ones, as ``avg_pool3d`` computes them, and the motion fields are averaged
        the same way. ``times`` replaces the camera times, e.g. to use coarser motion bins.
        A binned detector pixel is kept only if all its fine pixels are.
        """
        factor = np.asarray(volume_factor)
        shape = tuple(int(n) for n in np.asarray(self.volume_shape) // factor)
        world_from_ijk = self.projector.world_from_ijk.double().cpu().numpy().copy()
        xyz = factor[::-1].astype(np.float64)  # ijk = xyz
        world_from_ijk[:3, 3] += world_from_ijk[:3, :3] @ ((xyz - 1) / 2)
        world_from_ijk[:3, :3] *= xyz
        device = self.projector.sdd.device
        projector = NanoProjector(torch.zeros(shape, device=device), world_from_ijk,
                                  sdd=float(self.projector.sdd), n_samples=self.projector.n_samples)
        motion, spacing = None, None
        if self.motion is not None:
            kernel = tuple(int(k) for k in factor)
            def motion(t):
                field = self.motion(t).permute(3, 0, 1, 2)[None]
                return F.avg_pool3d(field, kernel)[0].permute(1, 2, 3, 0)
            spacing = (self.spacing.numpy() * xyz).tolist()
        mask = None
        if self.mask is not None:
            mask = bin_projections(self.mask[None, None], detector_factor)[0, 0] == 1
        return MotionCBCT(
            projector, [_binned_camera(c, detector_factor) for c in self.cameras], shape,
            motion=motion, times=self.times if times is None else times, spacing=spacing, mask=mask,
            implicit_backward_solver=self.implicit_backward_solver,
        )

    def _warp(self, x, t):
        if self.motion is None:
            return x
        field = self.motion(t).to(x).expand(x.shape[0], -1, -1, -1, -1)
        return warp_volume(x, field, self.spacing.to(x.device), torch.eye(3, device=x.device))

    def _project(self, volume, i):
        self.projector.update_volume(volume)
        return self.projector.project(self.cameras[i])

    def A(self, x, **kwargs):
        y = [None] * len(self.cameras)
        for t, indices in self.groups:
            x_t = self._warp(x, t)
            for i in indices:
                y[i] = torch.stack([self._project(volume[0], i) for volume in x_t])  # (B, H, W)
        y = torch.stack(y, dim=1)[:, None]
        return y if self.mask is None else y * self.mask

    def A_adjoint(self, y, **kwargs):
        if self.mask is not None:
            y = y * self.mask
        x = y.new_zeros(y.shape[0], 1, *self.volume_shape)
        for t, indices in self.groups:
            # P^T: backproject this state's projections onto the warped grid ...
            x_t = torch.zeros_like(x, requires_grad=True)
            with torch.enable_grad():
                for b in range(y.shape[0]):
                    for i in indices:
                        (self._project(x_t[b, 0], i) * y[b, 0, i]).sum().backward()
                # ... and W^T: pull it back to the reference state.
                if self.motion is not None:
                    reference = torch.zeros_like(x, requires_grad=True)
                    self._warp(reference, t).backward(x_t.grad)
                    x = x + reference.grad
                else:
                    x = x + x_t.grad
        return x
