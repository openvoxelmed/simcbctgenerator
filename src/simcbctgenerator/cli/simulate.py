"""Command line entry point for scanner simulation and acquisition replay."""

import argparse
from pathlib import Path

from ..utils.protocols import QUALITY, SCANNERS, list_protocols, resolve_config
from ..utils.config import MotionConfig


def main(argv=None):
    parser = argparse.ArgumentParser(prog="simcbct", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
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
    for command, help_text in [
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
            help="Acquisition NPZ" if command == "reconstruct" else "CT image in HU",
        )
        sub.add_argument(
            "output",
            type=Path,
            help="Acquisition NPZ"
            if command == "acquire"
            else "CBCT image (.mha or .nii.gz)",
        )
        if command != "reconstruct":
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
    if args.command == "protocols":
        for scanner in SCANNERS:
            print(scanner, *list_protocols(scanner), sep="  ")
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
        if args.command == "run":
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
        scan = sim.acquire(
            sitk.ReadImage(str(args.input)),
            motion=motion,
            seed=args.seed,
            scatter=args.scatter,
            noise=args.noise,
        )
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
