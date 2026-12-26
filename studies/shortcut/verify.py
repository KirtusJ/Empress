"""Recreate and compare the diagnostic artifacts outside the source tree."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

STUDY = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(out, script, threads=1):
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads))
    env.pop("PYTHONOPTIMIZE", None)
    return subprocess.run(
        [sys.executable, "-B", STUDY / script, out],
        cwd=out,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="also fit the three surface baselines from scratch",
    )
    args = parser.parse_args()
    samples = ("both.npy", "claim.npy", "evidence.npy")
    outputs = (
        "counts.json",
        "prompts.jsonl",
        "answers/gold.jsonl",
        "controls.json",
        "tests.log",
    )
    data = {}
    for entry in (STUDY / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        value, name = entry.split("  ", 1)
        data[name] = value
        if digest(STUDY / name) != value:
            raise SystemExit(f"Archived digest mismatch in {name}")
    if set(data) != set(samples + outputs):
        raise SystemExit("Incomplete diagnostic artifact manifest")
    with tempfile.TemporaryDirectory(prefix="empress-shortcut-") as d:
        scratch = Path(d)
        if args.refit:
            run(scratch, "fit.py", threads=2)
        else:
            for name in samples:
                shutil.copyfile(STUDY / name, scratch / name)
        run(scratch, "replay.py")
        run(scratch, "build.py")
        (scratch / "tests.log").write_bytes(run(scratch, "check.py"))
        for name, expected in data.items():
            if digest(scratch / name) != expected:
                raise SystemExit(f"Regenerated digest differs in {name}")
    print(
        "Matched all five generated outputs and three "
        + ("refitted" if args.refit else "archived")
        + " baseline arrays."
    )


if __name__ == "__main__":
    main()
