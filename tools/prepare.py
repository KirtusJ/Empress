"""Build the working data: cleaned prose, the tokenizer, and tokenised arrays.

    python tools/prepare.py --library data/library.json --raw <dir of fetched books> --out work

Writes work/prose.npz (token ids for train, validation and test), work/tokenizer.safetensors
and work/prepare.json (sizes and digests). Nothing here reads the network.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from empress import corpus, tasks, weights  # noqa: E402
from empress import tokenizer as tok  # noqa: E402
from empress.train import write_json  # noqa: E402


def task_text(n_records: int, seed: int) -> list[bytes]:
    """Text of generated records, so that the tokenizer has merges for their vocabulary."""
    rng = random.Random(seed)
    out = []
    for _ in range(n_records):
        if rng.random() < 0.2:
            s = tasks.arithmetic(rng)
            out.append((s.question + " " + s.answer).encode())
        else:
            c = tasks.training_case(rng)
            out.append((c.evidence_text() + c.claim_text() + " " + c.finding_text()).encode())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--tokenizer-prose-bytes", type=int, default=6_000_000)
    ap.add_argument("--tokenizer-records", type=int, default=20_000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    started = time.time()
    entries = corpus.load_list(args.library)
    parts = corpus.split_library(entries, args.raw)
    rng = random.Random(1)
    train = parts["train"]
    # a spread sample of the training prose for fitting merges: 64 KiB slices at random offsets
    slices, taken = [], 0
    while taken < min(args.tokenizer_prose_bytes, len(train)):
        at = rng.randrange(0, max(1, len(train) - 65536))
        slices.append(train[at:at + 65536])
        taken += 65536
    tokenizer = tok.train(slices + task_text(args.tokenizer_records, 2), args.vocab)
    if tokenizer.vocab_size != args.vocab:
        raise SystemExit("not enough text to reach the requested vocabulary")
    ids = {name: np.array(tokenizer.encode(body), dtype=np.int32) for name, body in parts.items()}
    for name, body in parts.items():
        assert tokenizer.decode(ids[name].tolist()) == body, "tokenizer did not round-trip the library"
    np.savez(os.path.join(args.out, "prose.npz"), **ids)
    weights.save(os.path.join(args.out, "tokenizer.safetensors"),
                 {"tokenizer.merges": np.asarray(tokenizer.merges, dtype=np.int32)}, {"format": "empress-tokenizer/1"})
    report = {
        "books": {"train": sum(e["split"] == "train" for e in entries), "test": sum(e["split"] == "test" for e in entries)},
        "bytes": {name: len(body) for name, body in parts.items()},
        "tokens": {name: int(len(v)) for name, v in ids.items()},
        "bytes_per_token": {name: len(parts[name]) / len(ids[name]) for name in parts},
        "text_sha256": {name: hashlib.sha256(body).hexdigest() for name, body in parts.items()},
        "tokenizer_sha256": hashlib.sha256(np.asarray(tokenizer.merges, dtype="<i4").tobytes()).hexdigest(),
        "vocab": tokenizer.vocab_size,
        "seconds": round(time.time() - started, 1),
    }
    write_json(os.path.join(args.out, "prepare.json"), report)
    print(report)


if __name__ == "__main__":
    main()
