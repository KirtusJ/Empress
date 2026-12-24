import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from empress import tasks  # noqa: E402
from empress import tokenizer as tok  # noqa: E402


@pytest.fixture(scope="session")
def small_tokenizer() -> tok.Tokenizer:
    """A tokenizer fitted on generated records and a little prose: enough merges to exercise every rule."""
    rng = random.Random(3)
    docs = []
    for _ in range(1500):
        c = tasks.training_case(rng)
        docs.append((c.evidence_text() + c.claim_text() + " " + c.finding_text()).encode())
    docs.append(b"the theory of the thing is that nature never deceives us; it is we who deceive ourselves. " * 40)
    docs.append("naïve café résumé coöperate ".encode() * 30)
    return tok.train(docs, 600)
