"""Command line entry point for scanner simulation and acquisition replay."""

import argparse
from pathlib import Path

from ..utils.protocols import QUALITY, SCANNERS, list_protocols, resolve_config
from ..utils.config import MotionConfig


def main(argv=None):
    parser = argparse.ArgumentParser(prog="simcbct", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dicom = commands.add_parser(
        "dicom", help="List linked CT, RTSTRUCT and RTPLAN UIDs"
    )
    dicom.add_argument("folder", type=Path)
    commands.add_parser("protocols", help="List protocols grouped by scanner")
    setup = argparse.ArgumentParser(add_help=False)
    setup.add_argument(
        "--scanner", choices=SCANNERS, help="Defaults to protocol vendor or elekta_xvi"
    )
    setup.add_argument(
        "--protocol", help="Scanner protocol name, YAML path or legacy system INI"
    )
    setup.add_argument(
        "--quality", choices=QUALITY, help="Override the protocol simulation settings"
    )
    setup.add_argument("--mas", type=float, help="Exposure in mAs per view")
    setup.add_argument("--kv", type=float, help="Tube potential in kV")
    setup.add_argument(
        "--detector-offset", type=float, help="Signed horizontal detector offset in mm"
    )
    inspect = commands.add_parser(
        "config", parents=[setup], help="Print resolved system settings"
    )
    inspect.add_argument(
        "--yaml", action="store_true", help="Print reusable YAML instead of JSON"
    )
    phantom = commands.add_parser("phantom", help="Apply a measured phantom to a CT")
    phantom.add_argument("input", type=Path)
    phantom.add_argument("measurement", type=Path)
    phantom.add_argument("output", type=Path)
    phantom.add_argument(
        "--native-grid",
        action="store_true",
        help="Keep the measurement size and spacing",
    )
    register = commands.add_parser(
        "register", help="Align an existing CT and CBCT pair"
    )
    register.add_argument("input", type=Path)
    register.add_argument("cbct", type=Path, help="CBCT image or XVI Reconstruction folder with --xvi")
    register.add_argument(
        "--xvi", action="store_true",
        help="Read a native XVI Reconstruction directory and prealign CT using the recorded correction",
    )
    register.add_argument(
        "--cbct-background",
        type=float,
        help="Known CBCT padding value to exclude from rigid alignment and evaluation",
    )
    register.add_argument("output", type=Path, help="Directory for aligned images")
    register.add_argument(
        "--rigid", action=argparse.BooleanOptionalAction, default=True
    )
    register.add_argument(
        "--report",
        action="store_true",
        help="Run IMPACT-Seg and save a pelvic Dice report with overlays",
    )
    register.add_argument(
        "--itk-impact",
        action="store_true",
        help="Use native ITKImpact with a cached Hugging Face MIND model or --impact-model",
    )
    register.add_argument(
        "--impact-model",
        type=Path,
        help="Enable deformable registration with a trusted 3D TorchScript feature model",
    )
    register.add_argument(
        "--impact-python", type=Path, help="Python interpreter with itk-impact"
    )
    register.add_argument("--impact-device", choices=["cpu", "cuda"], default="cpu")
    register.add_argument(
        "--impact-spacing",
        type=float,
        default=2.0,
        help="Registration grid spacing in mm",
    )
    register.add_argument(
        "--impact-regularization",
        type=float,
        default=1.25,
        help="IMPACT fine-stage regularization weight",
    )
    register.add_argument(
        "--elastix-parameters",
        type=Path,
        help="Use standalone elastix IMPACT with this parameter map",
    )
    register.add_argument(
        "--elastix-bin", type=Path, help="Directory with elastix and transformix"
    )
    register.add_argument(
        "--libtorch-dir", type=Path, help="Plugin runtime library directory"
    )
    air = register.add_mutually_exclusive_group()
    air.add_argument(
        "--pelvis-sct",
        action="store_true",
        help="Predict pelvic sCT with the optional Hugging Face model and blend air cavities",
    )
    air.add_argument(
        "--air-source-hu",
        type=Path,
        help="Calibrated CBCT or corrected sCT on the CBCT grid for COBRA cavity blending",
    )
    register.add_argument(
        "--body-mask", type=Path, help="Registered body mask on CBCT grid"
    )
    register.add_argument(
        "--lung-mask", type=Path, help="Exclude lungs from air copying"
    )
    register.add_argument(
        "--impact-seg",
        nargs="?",
        const="impact-seg-konfai",
        help="Evaluate pelvic organ alignment with IMPACT-Seg, optionally specify executable",
    )
    register.add_argument(
        "--ct-labels", type=Path, help="Precomputed IMPACT-Seg map of the registered CT"
    )
    register.add_argument(
        "--cbct-labels",
        type=Path,
        help="Precomputed IMPACT-Seg map of the measured CBCT",
    )
    for command, help_text in [
        ("segment", "Simulate CBCT and resample supplied or generated labels"),
        ("run", "Simulate CT to CBCT"),
        ("acquire", "Save uncorrected detector frames for replay"),
        ("reconstruct", "Reconstruct a saved acquisition"),
    ]:
        sub = commands.add_parser(
            command, help=help_text, parents=[] if command == "reconstruct" else [setup]
        )
        sub.add_argument(
            "input",
            type=Path,
            help="Acquisition NPZ"
            if command == "reconstruct"
            else "CT image in HU or recursive DICOM directory",
        )
        sub.add_argument(
            "output",
            type=Path,
            help="Directory for CBCT, CT and labels"
            if command == "segment"
            else "Acquisition NPZ"
            if command == "acquire"
            else "CBCT image (.mha or .nii.gz)",
        )
        if command == "segment":
            sub.add_argument(
                "--organs",
                nargs="+",
                required=True,
                help="Names in label order starting at 1",
            )
            sub.add_argument(
                "--labels", type=Path, help="Multi-label image on the CT grid"
            )
        if command != "reconstruct":
            for kind in ("series", "struct", "plan"):
                sub.add_argument(
                    f"--{kind}-uid", help="Select a linked DICOM case by UID"
                )
            sub.add_argument(
                "--auto-segment",
                action=argparse.BooleanOptionalAction,
                default=True,
                help="Generate missing masks only",
            )
            sub.add_argument("--seed", type=int, help="Poisson noise seed")
            sub.add_argument(
                "--motion", type=Path, help="MotionConfig JSON for momo-torch"
            )
            for flag in ["scatter", "noise"]:
                sub.add_argument("--" + flag, action=argparse.BooleanOptionalAction)
        if command != "acquire":
            for flag in ["scatter-correction", "beam-hardening-correction"]:
                sub.add_argument(
                    "--" + flag,
                    action=argparse.BooleanOptionalAction,
                    help="Override the saved correction setting",
                )
    args = parser.parse_args(argv)
    if args.command in ("segment", "register"):
        files = (
            ("simulated_cbct", "label_mask", "resampled_ct", "fov_mask")
            if args.command == "segment"
            else (
                "registered_ct",
                "cbct_image",
                "fov_mask",
                "virtual_ct",
                "pelvis_sct",
                "ct_air",
                "cbct_air",
                "air_weight",
                "ct_labels",
                "cbct_labels",
            )
        )
        targets = {(args.output / f"{key}.mha").resolve() for key in files}
        inputs = [
            p for k, p in vars(args).items() if isinstance(p, Path) and k != "output"
        ]
        if any(path is not None and path.resolve() in targets for path in inputs):
            parser.error("Choose a different output directory to preserve the inputs")
    if args.command == "dicom":
        from ..patient_setup.dicom import discover_dicom

        try:
            cases = discover_dicom(args.folder)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print("CT series UID", "RTSTRUCT UID", "RTPLAN UID", "Slices", sep="\t")
        for case in cases:
            print(
                case.series_uid,
                case.struct_uid or "-",
                case.plan_uid or "-",
                len(case.slices),
                sep="\t",
            )
        return
    if args.command == "protocols":
        for scanner in SCANNERS:
            print(scanner, *list_protocols(scanner), sep="  ")
        return
    if args.command in ("phantom", "register"):
        import SimpleITK as sitk

        if args.command == "phantom":
            from .. import PhantomPipeline, PhantomConfig

            if args.output.resolve() in (
                args.input.resolve(),
                args.measurement.resolve(),
            ):
                parser.error("Choose a different output path to preserve the inputs")
            pipeline = PhantomPipeline(
                PhantomConfig(phantom_path=str(args.measurement)),
                native_grid=args.native_grid,
            )
            image = pipeline.run(sitk.ReadImage(str(args.input)))
            args.output.parent.mkdir(exist_ok=True, parents=True)
            sitk.WriteImage(image, str(args.output))
        else:
            from .. import RegressionPipeline

            from ..registration import RegistrationConfig

            import json

            if args.itk_impact and args.elastix_parameters:
                parser.error("--itk-impact cannot use an elastix parameter map")
            if args.itk_impact and not args.impact_model:
                from ..registration.impact import mind_model

                args.impact_model = mind_model()
            if (
                args.elastix_parameters or args.impact_python
            ) and not args.impact_model:
                parser.error("IMPACT registration requires --impact-model")
            if args.elastix_parameters and (
                args.impact_python
                or args.impact_device != "cpu"
                or args.impact_spacing != 2
                or args.impact_regularization != 1.25
            ):
                parser.error(
                    "Configure standalone IMPACT settings in the elastix parameter file"
                )
            if (
                not args.pelvis_sct
                and not args.air_source_hu
                and (args.body_mask or args.lung_mask)
            ):
                parser.error("Cavity masks require --air-source-hu or --pelvis-sct")

            def read_optional(path):
                return sitk.ReadImage(str(path)) if path else None

            pipeline = RegressionPipeline(
                use_rigid=args.rigid,
                use_deformable=args.impact_model is not None,
                registration_config=RegistrationConfig(
                    model_path=args.impact_model,
                    elastix_parameters=args.elastix_parameters,
                    elastix_bin=args.elastix_bin,
                    libtorch_dir=args.libtorch_dir,
                    impact_python=args.impact_python,
                    device=args.impact_device,
                    spacing_mm=args.impact_spacing,
                    regularization=args.impact_regularization,
                ),
            )
            transform = None
            if args.xvi:
                from ..preprocessing.elekta_cbct_exporter import get_sitk_image_from_xvi

                try:
                    cbct, _, transform = get_sitk_image_from_xvi(
                        args.cbct, apply_correction=False, return_transform=True
                    )
                except (ImportError, ValueError, OSError) as exc:
                    parser.error(str(exc))
                if cbct is None:
                    parser.error("No XVI scan in the supplied Reconstruction directory")
            else:
                cbct = sitk.ReadImage(str(args.cbct))
            args.output.mkdir(exist_ok=True, parents=True)
            results = pipeline.run(
                sitk.ReadImage(str(args.input)),
                args.output,
                cbct,
                xvi_transform=transform,
                cbct_background=args.cbct_background,
                air_source_hu=read_optional(args.air_source_hu),
                pelvis_sct=args.pelvis_sct,
                body_mask=read_optional(args.body_mask),
                lung_mask=read_optional(args.lung_mask),
                report=args.report,
                impact_seg_executable=args.impact_seg,
                ct_labels=read_optional(args.ct_labels),
                cbct_labels=read_optional(args.cbct_labels),
            )
            for key, value in results.items():
                if isinstance(value, sitk.Image):
                    sitk.WriteImage(value, str(args.output / f"{key}.mha"))
            if "organ_metrics" in results and not args.report:
                (args.output / "organ_metrics.json").write_text(
                    json.dumps(results["organ_metrics"], indent=2) + "\n"
                )
        return
    if args.command != "reconstruct":
        try:
            config = resolve_config(
                args.scanner,
                args.quality,
                protocol=args.protocol,
                mas=args.mas,
                kv=args.kv,
                detector_offset=args.detector_offset,
            )
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
        if args.command == "config":
            print(config.to_yaml() if args.yaml else config.model_dump_json(indent=2))
            return
    import SimpleITK as sitk
    from ..simulator import Acquisition, Simulator

    settings = Path(str(args.output) + ".simulation.yaml")
    if (
        args.command != "reconstruct"
        and args.protocol
        and Path(args.protocol).resolve() in (settings.resolve(), args.output.resolve())
    ):
        parser.error("Choose a different output path to preserve the protocol")
    if args.input.resolve() in (settings.resolve(), args.output.resolve()):
        parser.error("Choose a different output path to preserve the input")
    if args.command == "reconstruct":
        scan = Acquisition.load(args.input)
    else:
        sim = Simulator(config=config)
        if args.command in ("run", "segment"):
            scatter = (
                args.scatter
                if args.scatter is not None
                else not sim.config.physics.no_scatter
            )
            if args.scatter_correction and not scatter:
                parser.error("--scatter-correction requires scatter")
            if args.beam_hardening_correction and not sim.config.physics.polychromatic:
                parser.error(
                    "--beam-hardening-correction requires polychromatic projection"
                )
        if args.command == "acquire" and sim.config.has_xml_geometry:
            parser.error("Portable archives currently require fixed geometry")
        motion = (
            MotionConfig.model_validate_json(args.motion.read_text())
            if args.motion
            else None
        )
        if args.input.is_dir():
            from ..patient import Patient

            try:
                ct = Patient.from_dicom(
                    args.input,
                    series_uid=args.series_uid,
                    struct_uid=args.struct_uid,
                    plan_uid=args.plan_uid,
                    structures={name: name for name in args.organs}
                    if args.command == "segment"
                    else None,
                    auto_segment=args.auto_segment,
                )
            except ValueError as exc:
                parser.error(str(exc))
        else:
            if args.series_uid or args.struct_uid or args.plan_uid:
                parser.error("DICOM selection requires a directory")
            ct = sitk.ReadImage(str(args.input))
        options = dict(
            motion=motion,
            seed=args.seed,
            scatter=args.scatter,
            noise=args.noise,
        )
        if args.command == "segment":
            from .. import SegmentationPipeline

            pipeline = SegmentationPipeline(
                args.organs, simulator=sim, use_totalsegmentator=args.auto_segment
            )
            source = {"patient": ct} if args.input.is_dir() else {"ct_image": ct}
            try:
                pipeline.run(
                    **source,
                    **options,
                    output_dir=args.output,
                    mask_image=sitk.ReadImage(str(args.labels))
                    if args.labels
                    else None,
                    scatter_correction=args.scatter_correction,
                    beam_hardening_correction=args.beam_hardening_correction,
                )
            except ValueError as exc:
                parser.error(str(exc))
            return
        scan = sim.acquire(ct, auto_segment=args.auto_segment, **options)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.command == "acquire":
        scan.save(args.output)
    else:
        image = scan.reconstruct(
            scatter_correction=args.scatter_correction,
            beam_hardening_correction=args.beam_hardening_correction,
        )
        sitk.WriteImage(image, str(args.output))
        scan.save_settings(
            args.output,
            scatter_correction=args.scatter_correction,
            beam_hardening_correction=args.beam_hardening_correction,
        )


if __name__ == "__main__":
    main()
