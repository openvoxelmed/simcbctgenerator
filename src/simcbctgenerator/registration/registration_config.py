###############################################################################
# simcbctgenerator
#
# Copyright 2025 Lukas Zimmermann and Michael Rauter
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###############################################################################

"""Native IMPACT registration options."""

from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class RegistrationConfig(BaseModel):
    """Single-output 3D TorchScript feature model and optional separate ITK interpreter."""

    model_config = ConfigDict(extra="forbid")
    model_path: Path | None = None
    impact_python: Path | None = None
    device: Literal["cpu", "cuda"] = "cpu"
    spacing_mm: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    regularization: float = Field(default=1.25, gt=0, allow_inf_nan=False)

    elastix_parameters: Path | None = None
    elastix_bin: Path | None = None
    libtorch_dir: Path | None = None

    @model_validator(mode="after")
    def check_backend(self):
        if self.elastix_parameters and self.impact_python:
            raise ValueError("Choose either standalone elastix or ITKImpact")
        if not self.elastix_parameters and (self.elastix_bin or self.libtorch_dir):
            raise ValueError("Supply elastix_parameters for standalone elastix")
        return self
