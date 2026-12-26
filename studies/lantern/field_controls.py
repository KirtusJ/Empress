"""Score two deliberately incomplete rules against the archived coded exercise.

Pass the path to fieldstudy-grid.json. This post-hoc diagnostic does no training
or model selection. It only reads saved results. Python standard library only.
"""

from collections import Counter
from itertools import permutations, product
import json
from pathlib import Path
import sys


def alternatives(a, b, claim):
    """The first two rules never check whether the correct line holds the value."""
    if claim[0] not in (a[0], b[0]):
        return ("UNRESOLVED",) * 3
    suffix = " E1" if a[0] == claim[0] else " E2"
    reject = "REFUTED" + suffix
    accept = "SUPPORTED" + suffix
    return (
        reject,
        accept if claim[1] in (a[1], b[1]) else reject,
        accept if claim in (a, b) else reject,
    )


def check(path):
    grid = json.loads(Path(path).read_bytes())
    keys = set()
    for pair in ("AB", "BD", "FG", "FI", "GI"):
        domain = "ABD" if pair[0] in "ABD" else "FGI"
        for a, b in permutations(pair):
            for x, y, k, v in product("345", "345", domain, "345"):
                keys.add((a + x, b + y, k + v))
    total = Counter()
    for a, b, claim, gold, project, text, ids, exact in grid["rows"]:
        key = (a, b, claim)
        if key not in keys:
            raise ValueError(f"Duplicate or unknown input {key}")
        keys.remove(key)
        r1, r2, oracle = alternatives(a, b, claim)
        if gold != oracle:
            raise ValueError(f"Gold disagrees with direct lookup for {key}")
        if type(project) is not bool or type(exact) is not bool:
            raise ValueError("Expected Boolean subset and exact flags")
        group = "project" if project else "additional"
        for scope in ("full", group):
            total[scope, "rows"] += 1
            total[scope, "saved"] += exact
            total[scope, "field_only"] += r1 == gold
            total[scope, "either_digit"] += r2 == gold
            total[scope, "lookup"] += oracle == gold
    if keys or total["project", "rows"] != 140:
        raise ValueError("Incomplete grid or wrong size for the project subset")
    cols = ("rows", "saved", "field_only", "either_digit", "lookup")
    print("scope", *cols)
    for group in ("project", "additional", "full"):
        print(group, *(total[group, col] for col in cols))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python field_controls.py PATH_TO_FIELDSTUDY_GRID_JSON")
    check(sys.argv[1])
