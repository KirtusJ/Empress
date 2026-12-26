"""Optional local adapter. No answers are loaded by this script."""

import json
import random
import sys

import torch

from study_paths import STUDY
from replay import measure, models, order, presence, storage
from empress import checkpoint, config, evaluate, model, records, tokenizer
from empress import tasks as t


def main():
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: checkpoint_run.py CHECKPOINT (--filter | OUTPUT.jsonl)"
        )
    torch.set_num_threads(1)
    cfg, weights, tok, _ = checkpoint.load(sys.argv[1])
    if sys.argv[2] == "--filter":
        fs = models(STUDY)
        for n in (20, 40):
            r = random.Random(424242)
            for split in ("combination", "entities", "phrasing"):
                for f in t.FAMILIES:
                    cs = [
                        t.held_out_case(r, family=f, want=y, split=split)
                        for y in t.LABELS
                        for _ in range(n)
                    ]
                    kept = [
                        c
                        for c in cs
                        if len(evaluate.case_item(tok, c).ids) <= cfg.context + 1
                    ]
                    print(
                        n,
                        split,
                        f,
                        "dropped",
                        len(cs) - len(kept),
                        measure(
                            kept,
                            dict(fs, storage=storage, order=order, presence=presence)
                            if f == "roles"
                            else fs,
                        ),
                    )
        return
    net = model.Empress(cfg)
    net.load_tensors(weights)
    net.eval()
    with open(sys.argv[2], "x") as dest:
        for line in (STUDY / "prompts.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line)
            rec = records.claim_prompt(tok, x["evidence"], x["claim"])
            limit = min(32, cfg.context - len(rec))
            finding = "OVERFLOW"
            if limit > 0:
                ids = evaluate.generate(net, rec, config.CH_OUTPUT, max_tokens=limit)
                if len(ids) == limit:
                    finding = "NO_EOS"
                elif any(tokenizer.is_control(i) for i in ids):
                    finding = "CONTROL"
                else:
                    finding = tok.decode(ids).decode("utf8", "replace")
            print(json.dumps(dict(id=x["id"], finding=finding)), file=dest)


if __name__ == "__main__":
    main()
