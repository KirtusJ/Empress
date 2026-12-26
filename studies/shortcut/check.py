"""Run upstream tests and scorer controls, then score surface baselines."""

import json
import runpy

from study_paths import ROOT, output_dir
from replay import models, order, presence, single, storage
from score import answer, load, score
from empress import tasks as t


def main():
    outdir = output_dir()
    tests = runpy.run_path(str(ROOT / "tests" / "test_tasks.py"))
    for k, f in tests.items():
        if k.startswith("test_"):
            f()
            print(k, "PASS")
    p = load(outdir / "prompts.jsonl")
    gold = load(outdir / "answers" / "gold.jsonl")
    assert (
        set(p) == set(gold)
        and len(p) == 2592
        and all(set(r) == {"id", "claim", "evidence"} for r in p.values())
    )
    oracle = {i: answer(x) for i, x in gold.items()}
    for x in score(oracle, gold).values():
        assert x["all_six_exact"] == x["groups"] and x["label_changes"] == 0
    bad = {i: v + " E99" for i, v in oracle.items()}
    assert all(
        x["exact"] == 0 and x["label"] == x["n"] for x in score(bad, gold).values()
    )
    try:
        score({}, gold)
    except ValueError:
        pass
    else:
        raise AssertionError
    print("perfect, corrupt citations and missing predictions PASS")
    out = {}
    for name, fn in dict(
        models(outdir), storage=storage, presence=presence, order=order, moved=single
    ).items():
        preds = {}
        for i, x in p.items():
            fam = gold[i]["family"]
            if (
                name in ["storage", "presence", "order"]
                and fam != "roles"
                or name == "moved"
                and fam != "sum"
            ):
                preds[i] = "SKIP"
                continue
            preds[i] = fn(t.Case(fam, x["evidence"], x["claim"], "", [], ""))
        out[name] = {
            f: {
                k: d[k]
                for k in (
                    "n",
                    "label",
                    "pairs",
                    "pair_label",
                    "nuisance_pairs",
                    "label_changes",
                )
            }
            for f, d in score(preds, gold).items()
            if (name not in ["storage", "presence", "order"] or f == "roles")
            and (name != "moved" or f == "sum")
        }
    (outdir / "controls.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
