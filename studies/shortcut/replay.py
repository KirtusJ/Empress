"""Quantify frequencies of surface cues with the upstream case generator."""

import json
import random
import re

import numpy as np

from study_paths import output_dir
from empress import baseline as b
from empress import tasks as t

S, R, U = t.LABELS


def models(outdir):
    out = {}
    for v in ["both", "claim", "evidence"]:
        m = b.Shallow(v)
        m.w = np.load(outdir / (v + ".npy"), allow_pickle=False)
        out[v] = m.predict
    return out


def kept(c):
    obj = next(w for w in c.claim.split() if w in t.OBJECTS)
    return any(line.startswith("the " + obj + " is kept in ") for line in c.evidence)


def storage(c):
    return U if kept(c) else S


def order(c):
    names = re.findall("[A-Z][a-z]+", c.claim)
    obj = next(w for w in c.claim.split() if w in t.OBJECTS)
    for line in c.evidence:
        if obj in line.rstrip(".").split() and all(
            n in line.split() or n + "." in line.split() for n in names
        ):
            return S if line.index(names[0]) < line.index(names[1]) else R
    return U


def presence(c):
    return S if order(c) != U else U


def single(c):
    tags = re.findall("[A-Z][0-9]{2}", c.claim)
    return (
        U
        if any(
            any(line.startswith("lot " + tag + " was moved") for tag in tags)
            for line in c.evidence
        )
        else S
    )


def measure(cs, fs):
    return dict(
        n=len(cs), **{k: sum(f(c) == c.label for c in cs) for k, f in fs.items()}
    )


def roles(cs):
    return dict(
        measure(cs, dict(storage=storage, order=order, presence=presence)),
        kept=[sum(kept(c) for c in cs if c.label == y) for y in t.LABELS],
        unique=len(set(c.key for c in cs)),
    )


def main():
    outdir = output_dir()
    fs = models(outdir)
    results = {}
    for n in (20, 40):
        rng = random.Random(424242)
        out = {}
        results[n] = out
        allcases = []
        for split in ("combination", "entities", "phrasing"):
            sub = out[split] = {}
            for f in t.FAMILIES:
                cs = [
                    t.held_out_case(rng, family=f, want=y, split=split)
                    for y in t.LABELS
                    for _ in range(n)
                ]
                assert all(t.is_held_out_key(c.key) or split == "entities" for c in cs)
                allcases.extend(cs)
                sub[f] = measure(cs, fs)
                if f == "roles":
                    sub[f].update(roles(cs))
                if f == "sum":
                    sub[f].update(measure(cs, dict(moved=single)))
        out["all"] = measure(allcases, fs)
        for novel in (False, True):
            pairs = [t.exchange_pair(rng, novel) for _ in range(n * 3)]
            out["pairs_novel_" + str(novel)] = {
                "pairs": len(pairs),
                **{
                    k: sum(all(fn(c) == c.label for c in p) for p in pairs)
                    for k, fn in dict(
                        fs, storage=storage, order=order, presence=presence
                    ).items()
                },
            }
    r = random.Random(61824)
    results["replicate"] = {}
    for split in ("raw", "combination", "entities", "phrasing"):
        cs = [
            t.make_case(r, family="roles", want=y)
            if split == "raw"
            else t.held_out_case(r, family="roles", want=y, split=split)
            for y in t.LABELS
            for _ in range(2000)
        ]
        results["replicate"][split] = roles(cs)
    (outdir / "counts.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
