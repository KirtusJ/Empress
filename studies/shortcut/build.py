"""Construct two shuffled panels and their separate synthetic answer key."""

import json
import random
import re
from collections import Counter
from itertools import permutations

import numpy as np

from study_paths import output_dir
from replay import R, S, U, kept
from empress import baseline as b
from empress import tasks as t


# Independent reader for the diagnostic grammar. No upstream judges or metadata.
def read(claim, ev):
    if "lots " in claim:
        tags = re.findall("[A-Z][0-9]{2}", claim)
        total = int(re.search(r"(\d+) units", claim)[1])
        counts = {}
        for i, line in enumerate(ev, 1):
            m = re.fullmatch(r"lot (\w+) holds (\d+) units\.", line)
            if m:
                counts[m[1]] = (int(m[2]), i)
        if not all(k in counts for k in tags):
            return U, []
        return (S if sum(counts[k][0] for k in tags) == total else R), sorted(
            counts[k][1] for k in tags
        )
    a, z = re.findall("[A-Z][a-z]+", claim)
    if "received" in claim:
        a, z = z, a
    obj = next(w for w in claim.split() if w in t.OBJECTS)
    for i, line in enumerate(ev, 1):
        if "kept" in line or obj not in line.split():
            continue
        x, y = re.findall("[A-Z][a-z]+", line)
        if "was given" in line:
            x, y = y, x
        return (S if (a, z) == (x, y) else R), [i]
    return U, []


def main():
    outdir = output_dir()
    models_views = ("both", "claim", "evidence")
    rng = random.Random(72781)
    gold = []
    inputs = []
    used = set()

    def add(f, group, variant, claim, ev, label, cites, key, style):
        y, cs = read(claim, ev)
        assert (label, cites) == (y, cs)
        uid = "%024x" % rng.getrandbits(96)
        inputs.append(dict(id=uid, claim=claim, evidence=ev))
        gold.append(
            dict(
                id=uid,
                family=f,
                group=group,
                variant=variant,
                label=y,
                cites=cs,
                key=key,
                style=style,
            )
        )
        return t.Case(f, ev, claim, y, cs, key)

    def bag(c):
        return Counter(" ".join(c.evidence).replace(".", "").split())

    for g in range(288):
        novel = bool(g // 144)
        frame = g // 48 % 3
        perm = list(permutations(range(3)))[g % 6]
        passive = g // 6 % 2
        reverse = g // 12 % 2
        while True:
            a, z = t._names(rng, 2, novel)
            o, d, h, k = rng.sample(t.OBJECTS, 4)
            key = "roles|" + "+".join(sorted([a, z])) + "|" + o
            if key not in used and (novel or t.is_held_out_key(key)):
                break
        used.add(key)
        claim = (
            f"{a} gave the {o} to {z}.",
            f"{z} received the {o} from {a}.",
            f"the {o} went from {a} to {z}.",
        )[frame]

        def give(x, y, w):
            return (
                f"{y} was given the {w} by {x}."
                if passive
                else f"{x} gave the {w} to {y}."
            )

        for v in range(2):
            arr = []
            for y in t.LABELS:
                x, bx = (z, a) if y == R or (y == U and g // 24 % 2) else (a, z)
                lines = [
                    give(x, bx, h if y == U else o),
                    give(z, a, d) if reverse else give(a, z, d),
                    f"the {o if v else k} is kept in bay {g % 89 + 1}.",
                ]
                c = add(
                    "roles",
                    g,
                    v,
                    claim,
                    [lines[i] for i in perm],
                    y,
                    [] if y == U else [perm.index(0) + 1],
                    key,
                    [novel, frame, passive],
                )
                assert kept(c) == bool(v)
                arr.append(c)
            assert bag(arr[0]) == bag(arr[1])
            assert all(
                np.array_equal(b.features(arr[0], view), b.features(arr[1], view))
                for view in models_views
            )
    for g in range(144):
        novel = bool(g // 72)
        frame = g // 24 % 3
        perm = list(permutations(range(4)))[g % 24]
        a, z, d, h = t._tags(rng, 4, novel)
        x, y, w = rng.sample(range(12, 90), 3)
        claim = (
            f"lots {a} and {z} together hold {x + y} units.",
            f"lots {z} and {a} together hold {x + y} units.",
            f"the total for lots {a} and {z} is {x + y} units.",
        )[frame]
        for v in range(2):
            arr = []
            for label in t.LABELS:
                tags = {S: [a, z, d, h], R: [a, d, z, h], U: [a, h, d, z]}[label]
                lines = [
                    f"lot {tag} holds {n} units." for tag, n in zip(tags, [x, y, w])
                ] + [f"lot {tags[3]} was moved to {'room' if v else 'bay'} 8."]
                ev = [lines[i] for i in perm]
                cites = (
                    []
                    if label == U
                    else sorted(
                        [perm.index(0) + 1, perm.index(1 if label == S else 2) + 1]
                    )
                )
                arr.append(
                    add(
                        "sum",
                        g,
                        v,
                        claim,
                        ev,
                        label,
                        cites,
                        "extra-sum-" + str(g),
                        [novel, frame],
                    )
                )
            assert bag(arr[0]) == bag(arr[1]) == bag(arr[2])
            for view in models_views:
                assert all(
                    np.array_equal(b.features(arr[0], view), b.features(c, view))
                    for c in arr
                )
    assert (
        len({x["id"] for x in inputs})
        == len(inputs)
        == len(set((x["claim"], tuple(x["evidence"])) for x in inputs))
    )
    rng.shuffle(inputs)
    (outdir / "answers").mkdir(exist_ok=True)
    for name, rows in [("prompts", inputs), ("answers/gold", gold)]:
        with (outdir / (name + ".jsonl")).open("w", encoding="utf-8") as file:
            for row in rows:
                print(json.dumps(row), file=file)


if __name__ == "__main__":
    main()
