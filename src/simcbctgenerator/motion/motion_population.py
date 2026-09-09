"""Correlated population model for fitted physical motion parameters."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


def flatten_parameter_record(
    record: Mapping[str, Tensor | float],
) -> tuple[list[str], Tensor]:
    """Flatten scalars/vectors with stable component names."""
    names: list[str] = []
    values: list[Tensor] = []
    axes = ("x", "y", "z")
    for name in sorted(record):
        value = torch.as_tensor(record[name], dtype=torch.float64).reshape(-1)
        if value.numel() == 1:
            names.append(name)
        else:
            for index in range(value.numel()):
                suffix = axes[index] if value.numel() == 3 else str(index)
                names.append(f"{name}.{suffix}")
        values.append(value)
    return names, torch.cat(values)


@dataclass(frozen=True)
class GaussianMotionPopulation:
    """Gaussian model in standardized transformed physical-parameter space."""

    parameter_names: tuple[str, ...]
    mean: Tensor
    scale: Tensor
    standardized_covariance: Tensor
    lower_bounds: Tensor
    upper_bounds: Tensor

    @classmethod
    def fit(
        cls,
        records: Sequence[Mapping[str, Tensor | float]],
        *,
        physical_bounds: Mapping[str, tuple[float, float]] | None = None,
        covariance_regularization: float = 1e-4,
    ) -> "GaussianMotionPopulation":
        """Estimate a correlation-preserving Gaussian from training patients only."""
        if not records:
            raise ValueError("at least one fitted parameter record is required")
        first_names, first_values = flatten_parameter_record(records[0])
        rows = [first_values]
        for record in records[1:]:
            names, values = flatten_parameter_record(record)
            if names != first_names:
                raise ValueError(
                    "all parameter records must contain identical shapes and keys"
                )
            rows.append(values)
        matrix = torch.stack(rows)
        mean = matrix.mean(dim=0)
        scale = matrix.std(dim=0, unbiased=False).clamp_min(1e-6)
        standardized = (matrix - mean) / scale
        if len(records) > 1:
            covariance = standardized.T.cov()
        else:
            covariance = torch.eye(matrix.shape[1], dtype=matrix.dtype)
        covariance = covariance + covariance_regularization * torch.eye(
            matrix.shape[1], dtype=matrix.dtype
        )

        bounds = physical_bounds or {}
        lower = []
        upper = []
        for name in first_names:
            base_name = name.rsplit(".", 1)[0] if "." in name else name
            low, high = bounds.get(
                name, bounds.get(base_name, (-float("inf"), float("inf")))
            )
            if low > high:
                raise ValueError(f"invalid bounds for {name}: {(low, high)}")
            lower.append(low)
            upper.append(high)
        return cls(
            tuple(first_names),
            mean,
            scale,
            covariance,
            torch.tensor(lower, dtype=torch.float64),
            torch.tensor(upper, dtype=torch.float64),
        )

    def sample(
        self,
        count: int,
        *,
        covariance_scale: float = 1.1,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Sample slightly beyond central range, then enforce physical bounds."""
        if count < 1 or covariance_scale <= 0:
            raise ValueError("count and covariance_scale must be positive")
        covariance = self.standardized_covariance * covariance_scale**2
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        root = eigenvectors @ torch.diag(eigenvalues.clamp_min(1e-10).sqrt())
        noise = torch.randn(
            count,
            len(self.parameter_names),
            dtype=self.mean.dtype,
            generator=generator,
        )
        samples = self.mean + (noise @ root.T) * self.scale
        return torch.maximum(
            torch.minimum(samples, self.upper_bounds), self.lower_bounds
        )

    def records_from_samples(self, samples: Tensor) -> list[dict[str, float]]:
        if samples.ndim != 2 or samples.shape[1] != len(self.parameter_names):
            raise ValueError("samples have incompatible shape")
        return [
            {
                name: float(value)
                for name, value in zip(self.parameter_names, row, strict=True)
            }
            for row in samples
        ]

    def save_json(self, path: str | Path) -> None:
        payload = {
            "parameter_names": list(self.parameter_names),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "standardized_covariance": self.standardized_covariance.tolist(),
            "lower_bounds": self.lower_bounds.tolist(),
            "upper_bounds": self.upper_bounds.tolist(),
            "convention": "transformed physical parameters; world/LPS mm and phase cycles",
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "GaussianMotionPopulation":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            tuple(payload["parameter_names"]),
            torch.tensor(payload["mean"], dtype=torch.float64),
            torch.tensor(payload["scale"], dtype=torch.float64),
            torch.tensor(payload["standardized_covariance"], dtype=torch.float64),
            torch.tensor(payload["lower_bounds"], dtype=torch.float64),
            torch.tensor(payload["upper_bounds"], dtype=torch.float64),
        )
