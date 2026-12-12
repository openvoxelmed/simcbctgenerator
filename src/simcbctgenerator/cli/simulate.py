"""Command line entry point for scanner simulation and acquisition replay."""

import argparse
from pathlib import Path

import SimpleITK as sitk

from ..simulator import Acquisition, QUALITY, SCANNERS, Simulator
from ..utils.config import MotionConfig


def main(argv=None):
    parser = argparse.ArgumentParser(prog="simcbct", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in [
        ("run", "Simulate CT to CBCT"),
        ("acquire", "Save uncorrected detector frames for replay"),
        ("reconstruct", "Reconstruct a saved acquisition"),
    ]:
        sub = commands.add_parser(command, help=help_text)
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
            sub.add_argument("--scanner", choices=SCANNERS, default="elekta_xvi")
            sub.add_argument("--quality", choices=QUALITY, default="balanced")
            sub.add_argument("--seed", type=int, help="Poisson noise seed")
            sub.add_argument(
                "--motion", type=Path, help="MotionConfig JSON for momo-torch"
            )
            for flag in ["scatter", "noise"]:
                sub.add_argument(
                    "--" + flag, action=argparse.BooleanOptionalAction, default=True
                )
        if command != "acquire":
            for flag in ["scatter-correction", "beam-hardening-correction"]:
                sub.add_argument(
                    "--" + flag,
                    action=argparse.BooleanOptionalAction,
                    help="Default on when the corresponding effect was simulated",
                )
    args = parser.parse_args(argv)
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a different output path to preserve the input")
    if args.command == "reconstruct":
        scan = Acquisition.load(args.input)
    else:
        if args.command == "run":
            if args.scatter_correction and not args.scatter:
                parser.error("--scatter-correction requires scatter")
            if args.beam_hardening_correction and args.quality == "fast":
                parser.error(
                    "--beam-hardening-correction requires balanced or reference"
                )
        sim = Simulator(args.scanner, args.quality)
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


if __name__ == "__main__":
    main()
