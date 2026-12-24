"""The training stream: windows of prose and windows of records, in a fixed order per seed."""
from __future__ import annotations

import random

import numpy as np

from . import records, tasks
from . import tokenizer as tok
from .config import CH_CONTROL, CH_TEXT


class Prose:
    """A tokenised body of text from which windows are drawn."""

    def __init__(self, ids: np.ndarray):
        self.ids = np.asarray(ids, dtype=np.int32)

    def window(self, rng: random.Random, n: int) -> list[int]:
        start = rng.randrange(0, len(self.ids) - n)
        return self.ids[start:start + n].tolist()


def task_record(tokenizer: tok.Tokenizer, rng: random.Random, p_arithmetic: float = 0.2) -> records.Record:
    if rng.random() < p_arithmetic:
        s = tasks.arithmetic(rng)
        return records.ask_record(tokenizer, s.question, s.answer)
    case = tasks.training_case(rng)
    return records.claim_record(tokenizer, case.evidence, case.claim_text(), case.finding_text())


def window(tokenizer: tok.Tokenizer, prose: Prose, rng: random.Random, length: int, p_text: float = 0.5) -> tuple[list[int], list[int]]:
    """One training window of exactly ``length`` tokens with its channels."""
    if rng.random() < p_text:
        ids = [tok.TEXT] + prose.window(rng, length - 1)
        return ids, [CH_CONTROL] + [CH_TEXT] * (length - 1)
    ids: list[int] = []
    channels: list[int] = []
    while True:
        record = task_record(tokenizer, rng)
        if len(ids) + len(record) > length:
            if not ids:           # a single record longer than the window: skip it
                continue
            break
        ids += record.ids
        channels += record.channels
    pad = length - len(ids)
    return ids + [tok.PAD] * pad, channels + [CH_CONTROL] * pad


def batches(tokenizer: tok.Tokenizer, prose: Prose, seed: int, batch: int, context: int, p_text: float = 0.5):
    """An endless, deterministic sequence of (ids, channels) arrays of shape [batch, context + 1]."""
    rng = random.Random(seed)
    while True:
        rows = [window(tokenizer, prose, rng, context + 1, p_text) for _ in range(batch)]
        yield (np.array([r[0] for r in rows], dtype=np.int64), np.array([r[1] for r in rows], dtype=np.int64))
