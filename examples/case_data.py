"""Local inspection cases. Supply your own data directory with SIMCBCT_DATA."""

import os
from pathlib import Path
import SimpleITK as sitk
from simcbctgenerator import Simulator

DATA = Path(
    os.environ.get(
        "SIMCBCT_DATA", Path(__file__).resolve().parents[1] / "test/test_data"
    )
)
OUTPUT = Path(os.environ.get("SIMCBCT_OUTPUT", "output/inspection"))


def path(name):
    file = DATA / name
    if not file.is_file():
        raise FileNotFoundError(
            f"Missing {file}. Set SIMCBCT_DATA to your case folder. See examples/README.md."
        )
    return file


def read(name):
    return sitk.ReadImage(str(path(name)))


def folder(name):
    out = OUTPUT / name
    out.mkdir(exist_ok=True, parents=True)
    print(f"Writing {out.resolve()}")
    return out


def simulator():
    return Simulator(protocol=os.environ.get("SIMCBCT_PROTOCOL", "pelvis"))
