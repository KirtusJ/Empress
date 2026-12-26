"""Fit three surface-only views on a shared sample of generated training cases."""

import random

import numpy as np

from study_paths import output_dir
from empress import baseline as b
from empress import tasks as t


def main():
    outdir = output_dir()
    r = random.Random(731031)
    train = [t.training_case(r) for _ in range(3000)]
    for v in ["both", "claim", "evidence"]:
        m = b.Shallow(v).fit(train)
        np.save(outdir / (v + ".npy"), m.w, allow_pickle=False)
        print(v, flush=True)


if __name__ == "__main__":
    main()
