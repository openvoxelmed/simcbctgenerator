# Python API

Import the [application pipelines](api/pipelines.md) from `simcbctgenerator`. The [patient loader](api/patient.md) resolves DICOM references. [Scanner configuration](api/advanced-configuration.md) explains protocol precedence and units.

::: simcbctgenerator.simulator.Simulator
    options:
      members: [__init__, from_metadata, acquire, run, reconstruct]
      show_source: false

::: simcbctgenerator.simulator.Acquisition
    options:
      members: [projection_image, save, load, save_settings, line_integrals, reconstruct]
      show_source: false
