"""Trivial strategies that a real result has to beat.

``Shallow`` is a linear classifier over surface features of a case: which
words occur in the claim and in the evidence, how many claim words and claim
numbers also occur in the evidence, and how many lines there are. It reads
no structure. If it scores well on a family, that family can be passed
without checking anything, and a high score from the network there shows
little.

The same classifier restricted to the claim, or to the evidence, measures
how much each half gives away on its own.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np

from . import tasks

_WORD = re.compile(r"[A-Za-z]+|\d+")
N_FEATURES = 4096


def _slot(name: str) -> int:
    return tasks._digest("feature:" + name) % N_FEATURES


def features(case: tasks.Case, view: str = "both") -> np.ndarray:
    x = np.zeros(N_FEATURES, dtype=np.float32)
    claim_words = _WORD.findall(case.claim_text())
    evidence_words = [w for line in case.evidence for w in _WORD.findall(line)]
    def bag(prefix: str, words: Sequence[str]) -> None:
        for w in words:
            x[_slot(prefix + ("#" if w.isdigit() else w.lower()))] += 1.0
    if view in ("both", "claim"):
        bag("c:", claim_words)
    if view in ("both", "evidence"):
        bag("e:", evidence_words)
        x[_slot(f"lines:{len(case.evidence)}")] = 1.0
    if view == "both":
        pool = set(evidence_words)
        shared = sum(w in pool for w in claim_words)
        numbers = [w for w in claim_words if w.isdigit()]
        x[_slot(f"shared:{min(shared, 12)}")] = 1.0
        x[_slot(f"missing:{min(len(claim_words) - shared, 6)}")] = 1.0
        x[_slot(f"numbers_found:{sum(w in pool for w in numbers)}of{len(numbers)}")] = 1.0
        x[_slot("family:" + case.family)] = 1.0
    x[_slot("bias")] = 1.0
    return x


class Shallow:
    def __init__(self, view: str = "both"):
        self.view = view
        self.w = np.zeros((N_FEATURES, len(tasks.LABELS)), dtype=np.float64)

    def fit(self, cases: Iterable[tasks.Case], epochs: int = 300, rate: float = 0.5) -> "Shallow":
        cases = list(cases)
        x = np.stack([features(c, self.view) for c in cases]).astype(np.float64)
        y = np.array([tasks.LABELS.index(c.label) for c in cases])
        onehot = np.eye(len(tasks.LABELS))[y]
        for _ in range(epochs):
            z = x @ self.w
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            self.w -= rate * (x.T @ (p - onehot) / len(cases) + 1e-4 * self.w)
        return self

    def predict(self, case: tasks.Case) -> str:
        return tasks.LABELS[int(np.argmax(features(case, self.view).astype(np.float64) @ self.w))]

    def accuracy(self, cases: Iterable[tasks.Case]) -> float:
        cases = list(cases)
        return sum(self.predict(c) == c.label for c in cases) / len(cases)
