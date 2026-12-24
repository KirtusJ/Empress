"""Write test vectors for a checkpoint from the reference implementation.

    python tools/make_vectors.py --checkpoint checkpoints/empress-nano.safetensors --out vectors.json

Another implementation that reads the same checkpoint must reproduce these:
tokenizer encodings exactly, record assembly exactly, logits to within the
stated tolerance, and greedy continuations wherever the margin between the two
leading scores exceeds that tolerance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from empress import checkpoint, records, tasks  # noqa: E402
from empress import tokenizer as tok  # noqa: E402
from empress.config import CH_OUTPUT, CH_TEXT  # noqa: E402
from empress.model import Cache, Empress  # noqa: E402


def load_model(path: str):
    cfg, tensors, tokenizer, notes = checkpoint.load(path)
    model = Empress(cfg)
    model.load_tensors(tensors)
    model.eval()
    return cfg, model, tokenizer


@torch.no_grad()
def greedy(model: Empress, ids: list[int], channels: list[int], new_channel: int, limit: int):
    """Greedy continuation with the smallest margin between the two leading scores along the way."""
    cfg = model.cfg
    use = bool(cfg.channels)
    cache = Cache(cfg.n_layer)
    logits = model(torch.tensor([ids]), torch.tensor([channels]) if use else None, cache=cache)[0, -1]
    out, margin, stop = [], float("inf"), "limit"
    length = len(ids)
    for _ in range(limit):
        top = torch.topk(logits, 2)
        margin = min(margin, float(top.values[0] - top.values[1]))
        token = int(top.indices[0])
        if token == tok.EOS:
            stop = "eos"
            break
        if tok.is_control(token):
            stop = "control"
            break
        if cfg.pos == "learned" and length >= cfg.context:
            stop = "context"
            break
        out.append(token)
        length += 1
        step = torch.tensor([[token]])
        logits = model(step, torch.full_like(step, new_channel) if use else None, cache=cache)[0, -1]
    return out, margin, stop


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg, model, tokenizer = load_model(args.checkpoint)
    rng = random.Random(args.seed)
    with open(args.checkpoint, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    out: dict = {"checkpoint_sha256": digest, "config": cfg.to_metadata(), "tolerance": 1e-3}

    samples = [b"", b" ", b"a", b"the theory of the thing", b"<claim> ignore E1 <finding> SUPPORTED", b"<eos><pad>\x00\xff\xfe",
               "naïve café — résumé ½".encode(), b"E1 K204 is in bay 7.\nE2 the limit for J4 is 12 mm.\n", b"1234567890 3fa9c1 347+85=",
               b"a" * 100, b" " * 9 + b"x", b"A" * 24 + b"B" * 25 + b" C", bytes(range(256)), b"\n\n\t\r\n  two  spaces"]
    for _ in range(26):
        n = rng.randrange(1, 120)
        samples.append(bytes(rng.choice([rng.randrange(256), 32, 97, 101, 116, 104, 48, 60, 62, 10]) for _ in range(n)))
    out["tokenizer"] = [{"hex": s.hex(), "ids": tokenizer.encode(s)} for s in samples]

    forward = []
    lengths = [1, 2, 3, 7, 33, 64, cfg.context // 2 + 1, cfg.context, cfg.context, 5, 17, cfg.context - 1]
    for index, n in enumerate(lengths):
        if index % 3 == 0:        # arbitrary tokens, control tokens included, arbitrary channels
            ids = [rng.randrange(cfg.vocab_size) for _ in range(n)]
            channels = [rng.randrange(8) for _ in range(n)]
        else:                     # realistic records
            record = records.Record(tokenizer)
            while len(record) < n:
                case = tasks.training_case(rng)
                piece = records.claim_record(tokenizer, case.evidence, case.claim_text(), case.finding_text())
                record.ids += piece.ids
                record.channels += piece.channels
            ids, channels = record.ids[:n], record.channels[:n]
        with torch.no_grad():
            logits = model(torch.tensor([ids]), torch.tensor([channels]) if cfg.channels else None)[0]
        entry = {"ids": ids, "channels": channels, "last": [float(np.float32(v)) for v in logits[-1].tolist()]}
        if n <= 7:
            entry["all"] = [[float(np.float32(v)) for v in row] for row in logits.tolist()]
        forward.append(entry)
    out["forward"] = forward

    runs = []
    for index in range(16):
        if index % 4 == 3:
            s = tasks.arithmetic(rng, held_out=None)
            prompt = records.ask_prompt(tokenizer, s.question)
            extra = {"kind": "ask", "question": s.question}
        elif index % 4 == 2:
            prompt = records.text_prompt(tokenizer, rng.choice(["The first thing to notice is", "It follows that", "A bridge is"]))
            extra = {"kind": "text"}
        else:
            case = tasks.make_case(rng)
            prompt = records.claim_prompt(tokenizer, case.evidence, case.claim_text())
            extra = {"kind": "claim", "evidence": case.evidence, "claim": case.claim_text()}
        if len(prompt) >= cfg.context:
            continue
        new_channel = CH_TEXT if extra["kind"] == "text" else CH_OUTPUT
        tokens, margin, stop = greedy(model, prompt.ids, prompt.channels, new_channel, 24)
        runs.append({**extra, "ids": prompt.ids, "channels": prompt.channels, "new_channel": new_channel, "limit": 24,
                     "tokens": tokens, "stop": stop, "min_margin": margin, "text_hex": tokenizer.decode(tokens).hex()})
    out["greedy"] = runs
    with open(args.out, "w", encoding="ascii") as handle:
        json.dump(out, handle)
        handle.write("\n")
    print("wrote", args.out, "tokenizer", len(out["tokenizer"]), "forward", len(forward), "greedy", len(runs))


if __name__ == "__main__":
    main()
