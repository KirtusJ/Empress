"""Score predictions against the public diagnostic answer key."""

import json
import re
import sys
from pathlib import Path


def load(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        if x["id"] in out:
            raise ValueError("duplicate id")
        out[x["id"]] = x
    return out


def answer(x):
    return x["label"] + "".join(" E%d" % i for i in x["cites"])


def score(p, gold):
    if set(p) != set(gold):
        raise ValueError("wrong id set")
    result = {}
    for family in ["roles", "sum"]:
        rows = {
            (x["group"], x["variant"], x["label"]): i
            for i, x in gold.items()
            if x["family"] == family
        }
        groups = sorted({k[0] for k in rows})
        pred = {i: p[i].split(" ")[0] for i in rows.values()}
        ok = {i: pred[i] == gold[i]["label"] for i in rows.values()}
        exact = {i: p[i] == answer(gold[i]) for i in rows.values()}
        pairs = [
            [rows[g, v, y] for y in ("SUPPORTED", "REFUTED")]
            for g in groups
            for v in range(2)
        ]
        changes = [
            [rows[g, v, y] for v in (0, 1)]
            for g in groups
            for y in ("SUPPORTED", "REFUTED", "UNRESOLVED")
        ]
        result[family] = dict(
            n=len(rows),
            label=sum(ok.values()),
            exact=sum(exact.values()),
            malformed=sum(
                not re.fullmatch(
                    r"(SUPPORTED|REFUTED|UNRESOLVED)( E[1-9][0-9]*)*", p[i]
                )
                for i in rows.values()
            ),
            pairs=len(pairs),
            pair_label=sum(ok[a] and ok[b] for a, b in pairs),
            pair_exact=sum(exact[a] and exact[b] for a, b in pairs),
            nuisance_pairs=len(changes),
            label_changes=sum(pred[a] != pred[b] for a, b in changes),
            nuisance_both_exact=sum(exact[a] and exact[b] for a, b in changes),
            groups=len(groups),
            all_six_exact=sum(
                all(
                    exact[rows[g, v, y]]
                    for v in (0, 1)
                    for y in ("SUPPORTED", "REFUTED", "UNRESOLVED")
                )
                for g in groups
            ),
        )
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            score(
                {i: x["finding"] for i, x in load(sys.argv[1]).items()},
                load(Path(__file__).resolve().parent / "answers" / "gold.jsonl"),
            ),
            indent=2,
        )
    )
