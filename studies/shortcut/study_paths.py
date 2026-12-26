"""Locate the repository and keep regeneration in a separate directory."""

import argparse
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))


def output_dir():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination", type=Path, help="scratch directory used by this replay"
    )
    dest = parser.parse_args().destination.resolve()
    if dest == STUDY or STUDY in dest.parents:
        parser.error("Choose an output directory outside the checked-in study.")
    dest.mkdir(exist_ok=True, parents=True)
    return dest
