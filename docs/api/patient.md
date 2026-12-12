# Load a DICOM planning case

Point the simulator at one directory. The reader scans nested folders without requiring file extensions, scanner-specific names, or an XVI installation.

```bash
uv run simcbct dicom ./case
uv run simcbct run ./case cbct.mha --scanner elekta_xvi --protocol pelvis
```

Discovery lists the CT Series Instance UID and the SOP Instance UIDs of any linked RTSTRUCT and RTPLAN. The reader follows explicit series and image references from the structure set and the structure set reference from the plan. It never uses folder order to choose a plan. With more than one candidate, specify `--series-uid`, `--struct-uid` or `--plan-uid` as needed.

```python
from simcbctgenerator import Patient, Simulator, discover_dicom

cases = discover_dicom("./case")
patient = Patient.from_dicom(
    "./case",
    structures={"lung": "Lungs", "heart": "Heart", "spine": "Vertebrae"},
    auto_segment=False,
)
sim = Simulator(scanner="elekta_xvi", protocol="thorax")
scan = sim.acquire(patient)
```

- The loader supports conventional single-frame CT slices on a regular grid, closed planar RTSTRUCT contours, and RTPLAN with one common beam isocenter. Without a linked plan the CT midpoint is used. DICOM SEG, enhanced CT, dose files and registration objects are outside this loader's scope. Native XVI files retain their separate importer.
- For multiple matches, pass `series_uid=`, `struct_uid=` or `plan_uid=` to `Patient.from_dicom`. Scanner and simulation settings are selected independently of the DICOM vendor.
- The optional `structures` mapping translates canonical names to case-insensitive ROI names. The loader also looks for `lung`, `heart`, `spine` and `bowel` by name. Supply `masks={"heart": heart_image}` on the original LPS CT grid to override an RTSTRUCT mask.
- When motion is enabled, explicit motion masks take priority, followed by patient masks. Automatic segmentation fills missing organs only. Use `--no-auto-segment` or `auto_segment=False` to require supplied motion masks.


## Motion inputs

Pelvis requires bowel. Thorax requires lung, heart and spine. Abdomen uses all four. Pass `motion_surrogate={"lung": lung_mask}` to override a single organ. Explicit motion masks must match the input CT grid. For a loaded patient use the shifted grid of `patient.ct_image`.

For in-memory images use `Patient.from_images(ct)` and populate `patient.mask_dictionary` with named masks. The CT midpoint becomes the origin. Pass a CT directly to the simulator if no patient-specific setup is needed.
