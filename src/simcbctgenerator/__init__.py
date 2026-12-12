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

"""SimCBCTGenerator - Framework for generating simulated CBCTs with realistic noise and motion."""

__version__ = "2.0.0a1"

from importlib import import_module

# Keep tensor-only motion imports independent of the CUDA simulation stack.
_EXPORT_MODULES = {
    "Simulator": ".simulator",
    "Acquisition": ".simulator",
    "scanner_config": ".simulator",
    "Patient": ".patient",
    "FourDCTGenerator": ".generate_4d_ct",
    "DRRGenerator": ".generate_projections",
    "SyntheticCBCTReconstruction": ".cbct_reconstruction",
    "PhantomGenerator": ".phantom_generator",
    "MotionConfig": ".utils.config",
    "CBCTSystemConfig": ".utils.config",
    "GeometryConfig": ".utils.config",
    "PhysicsConfig": ".utils.config",
    "ReconstructionVolumeConfig": ".utils.config",
    "PatientConfig": ".utils.config",
    "PhantomConfig": ".utils.config",
    "Vendor": ".utils.config",
    "BaseCBCTSimulator": ".simulation",
    "PhantomCBCTSimulator": ".simulation",
    "SimulationResult": ".simulation",
    "StandardCBCTSimulator": ".simulation",
    "PhantomPipeline": ".api",
    "ProjectionPipeline": ".api",
    "SegmentationPipeline": ".api",
    "RegressionPipeline": ".api",
}


def __getattr__(name: str):
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "Simulator", "Acquisition", "scanner_config",
    "__version__",
    "Patient",
    "PatientConfig",
    "FourDCTGenerator",
    "DRRGenerator",
    "CBCTSystemConfig",
    "PhysicsConfig",
    "GeometryConfig",
    "ReconstructionVolumeConfig",
    "SyntheticCBCTReconstruction",
    "PhantomGenerator",
    "PhantomConfig",
    "Vendor",
    "BaseCBCTSimulator",
    "SimulationResult",
    "StandardCBCTSimulator",
    "PhantomCBCTSimulator",
    "MotionConfig",
    "ProjectionPipeline",
    "PhantomPipeline",
    "SegmentationPipeline",
    "RegressionPipeline",
]
