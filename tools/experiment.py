"""Run matched training comparisons.

    python tools/experiment.py --work work --out experiments/runs --steps 1500 --jobs empress:1,predecessor:1

Each job trains one arm with one seed and writes one JSON file. A line is
appended to the ledger when a job starts and when it ends, so that every run
that was started is on record whether or not it finished.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from empress import checkpoint, data, evaluate, weights  # noqa: E402
from empress.config import Config, empress_network, predecessor_network  # noqa: E402
from empress.tokenizer import Tokenizer  # noqa: E402
from empress.train import fit, write_json  # noqa: E402


def arms(vocab: int, context: int) -> dict[str, Config]:
    """Every arm has the predecessor's width and depth and, to within 0.2%, its parameter count."""
    core = dict(vocab_size=vocab, context=context)
    return {
        "predecessor": predecessor_network(vocab, context),
        # the Empress block with the provenance channel off: the architecture alone
        "empress": empress_network(channels=0, **core),
        # one component put back to the predecessor's choice at a time, MLP width adjusted to keep the size
        "no_rope": empress_network(channels=0, pos="learned", d_ff=256, **core),
        "no_swiglu": empress_network(channels=0, mlp="gelu", d_ff=399, **core),
        "no_qknorm": empress_network(channels=0, qk_norm=False, **core),
        "no_rms": empress_network(channels=0, norm="layer", **core),
        # the Empress block with the provenance channel on
        "channel": empress_network(**core),
    }


def load_work(work: str) -> tuple[Tokenizer, dict[str, np.ndarray]]:
    tensors, meta = weights.load(os.path.join(work, "tokenizer.safetensors"))
    if meta.get("format") != "empress-tokenizer/1":
        raise SystemExit("not a tokenizer file")
    prose = np.load(os.path.join(work, "prose.npz"), allow_pickle=False)
    return Tokenizer(tensors["tokenizer.merges"].tolist()), {name: prose[name] for name in ("train", "validation", "test")}


def commit() -> str:
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def ledger(path: str, entry: dict) -> None:
    entry = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **entry}
    with open(path, "a", encoding="ascii") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", required=True, help="comma-separated arm:seed pairs")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="", help="suffix for result file names, e.g. a learning-rate label")
    ap.add_argument("--purpose", default="comparison")
    ap.add_argument("--p-text", type=float, default=0.5, help="share of training windows that are prose")
    ap.add_argument("--marks", default="1.0", help="fractions of the run at which to measure, comma-separated")
    ap.add_argument("--per-cell", type=int, default=20)
    ap.add_argument("--pairs", type=int, default=60)
    ap.add_argument("--sums", type=int, default=120)
    ap.add_argument("--attacks", type=int, default=100)
    ap.add_argument("--save", default="", help="directory in which to save each trained network as a checkpoint")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    book = os.path.join(args.out, "..", "ledger.jsonl")
    tokenizer, prose = load_work(args.work)
    table = arms(tokenizer.vocab_size, args.context)
    suite = evaluate.build_suite(tokenizer, {"validation": prose["validation"], "test": prose["test"]}, max_tokens=args.context,
                                 per_cell=args.per_cell, n_pairs=args.pairs, n_sums=args.sums, n_attack=args.attacks)
    train_prose = data.Prose(prose["train"])
    head = commit()
    for job in args.jobs.split(","):
        arm, seed = job.split(":")
        seed = int(seed)
        cfg = table[arm]
        name = f"{arm}-s{seed}{args.tag}"
        ledger(book, {"event": "start", "run": name, "purpose": args.purpose, "steps": args.steps, "lr": args.lr, "commit": head})
        started = time.time()
        model, record = fit(cfg, tokenizer, train_prose, seed=seed, steps=args.steps, batch=args.batch, peak_lr=args.lr,
                            threads=args.threads, checkpoints=tuple(float(f) for f in args.marks.split(",")),
                            measure=lambda m: evaluate.evaluate(m, tokenizer, suite, args.context),
                            log=lambda line, name=name: print(name, line, flush=True), p_text=args.p_text)
        record.update({"arm": arm, "purpose": args.purpose, "commit": head, "suite_items": len(suite.items), "p_text": args.p_text})
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            record["checkpoint_sha256"] = checkpoint.save(os.path.join(args.save, name + ".safetensors"), cfg, model.tensors(), tokenizer)
        path = os.path.join(args.out, name + ".json")
        write_json(path, record)
        with open(path, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        ledger(book, {"event": "end", "run": name, "seconds": round(time.time() - started, 1), "result_sha256": digest})
        final = record["measurements"][str(args.steps)]
        print(name, "DONE", "bpb", round(final["prose_bits_per_byte"]["validation"], 4),
              "claims", final["claims"]["combination"]["label"]["rate"], "sec/step", round(record["seconds_per_step"], 3), flush=True)


if __name__ == "__main__":
    main()
