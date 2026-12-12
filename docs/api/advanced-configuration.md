# Select and fine-tune a protocol

List scanner protocols, inspect settings without loading the projector, then reuse the exported YAML.

```bash
uv run simcbct protocols
uv run simcbct config --scanner elekta_xvi --protocol pelvis --mas 0.8 --yaml > my_scan.yaml
uv run simcbct acquire ct.nii.gz scan.npz --protocol my_scan.yaml --detector-offset -90
```

```python
from simcbctgenerator import Simulator
import SimpleITK as sitk

sim = Simulator(scanner="elekta_xvi", protocol="pelvis", mas=0.8, detector_offset=-90)
cbct = sim.run(sitk.ReadImage("ct.nii.gz"), seed=7)
```

To design a protocol from scanner defaults, create a YAML file with only the settings you want to change. To start from an existing protocol, export it with the command above.

```yaml
schema_version: 2
scanner: elekta_xvi
name: example
quality: balanced
physics:
  kv: 120
  mas: 0.8
  scatter_correction: true
  water_correction: true
geometry:
  detector_offset: -90
  angle_increments: 0.5
reconstruction:
  recon_size: [410, 66, 410]
  recon_origin: [-204.5, -130, -204.5]
  recon_spacing: [1, 4, 1]
```

- Scanner settings come from scanner YAML. Protocols set exposure, geometry and reconstruction, and quality presets control sampling. The Elekta abdomen and thorax protocols share the same scanner settings. Motion is supplied separately.
- Explicit protocol fields override implicit quality defaults. An explicit CLI or API quality overrides the corresponding simulation settings. Direct exposure and offset overrides apply last. A conflicting scanner is rejected.
- Use lowercase keys, numeric values without quotes, and `true` or `false`. Unknown and duplicate keys, anchors, unsupported schema versions and invalid dimensions fail before acquisition. Distances are in mm, angles in degrees and `mas` is mAs per view. Changing kV with `--kv` clears the previous calibrated photon flux.
- Each run, acquire or reconstruct output and Python `scan.save(path)` gets a reusable `<output>.simulation.yaml` file with the resolved system settings. In memory, use `sim.config.to_yaml()` or `CBCTSystemConfig.from_yaml(path)`. Keep the NPZ for identical noisy frames, seeds and motion metadata. An exported protocol alone does not capture those frames or motion.
- The V2 simulator accepts old system INIs and legacy preset names. Only the scanner settings are imported. Configure application options directly in Python or on the CLI. Patient-specific metadata YAML remains a separate input.
