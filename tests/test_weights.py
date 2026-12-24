"""Weight files: strict, canonical, and a subset of what the reference library accepts."""
import random
import struct

import numpy as np
import pytest

from empress import weights
from format_cases import cases

CASES = cases()


@pytest.mark.parametrize("name,blob,ok", CASES, ids=[c[0] for c in CASES])
def test_hand_made_files(name, blob, ok):
    if ok:
        tensors, meta = weights.loads(blob)
        assert weights.dumps(tensors, meta) == blob, "an accepted file is exactly what the writer would write"
    else:
        with pytest.raises(weights.WeightFileError):
            weights.loads(blob)


def sample():
    rng = np.random.default_rng(0)
    return {"embed.token": rng.standard_normal((30, 8)).astype(np.float32), "final.norm": np.ones(8, dtype=np.float32),
            "tokenizer.merges": np.array([[97, 98], [272, 99]], dtype=np.int32)}


def test_round_trip_and_canonical_bytes():
    blob = weights.dumps(sample(), {"format": "x", "note.a": "hello there"})
    tensors, meta = weights.loads(blob)
    assert meta == {"format": "x", "note.a": "hello there"}
    for name, array in sample().items():
        assert tensors[name].dtype == array.dtype and (tensors[name] == array).all()
    assert weights.dumps(tensors, meta) == blob
    assert len(blob[8:8 + struct.unpack("<Q", blob[:8])[0]]) % 8 == 0


def test_the_reference_library_reads_our_files_and_writes_the_same_bytes():
    st = pytest.importorskip("safetensors.numpy")
    blob = weights.dumps(sample(), {"format": "x"})
    theirs = st.load(blob)
    ours, _ = weights.loads(blob)
    assert set(theirs) == set(ours) and all((theirs[k] == ours[k]).all() and theirs[k].dtype == ours[k].dtype for k in ours)
    assert st.save(sample(), {"format": "x"}) == blob


def test_whatever_we_accept_the_reference_accepts_identically():
    """Mutate a valid file many ways. Wherever this reader says yes, the reference must say yes with the same contents."""
    st = pytest.importorskip("safetensors.numpy")
    rng = random.Random(0)
    base = weights.dumps(sample(), {"format": "x", "k": "v"})
    n = struct.unpack("<Q", base[:8])[0]
    accepted = rejected = 0
    for _ in range(6000):
        blob = bytearray(base)
        for _ in range(rng.choice((1, 1, 1, 2, 3))):
            how = rng.random()
            if len(blob) < 8 + n:
                break                                # already truncated into the header: nothing further to edit
            if how < 0.45:
                i = rng.randrange(8, 8 + n)
                blob[i] = rng.choice(b'{}[]",:0123456789 abFI_.\\\n\x00') if rng.random() < 0.8 else rng.randrange(256)
            elif how < 0.6:
                i = rng.randrange(len(blob))
                blob[i] = rng.randrange(256)
            elif how < 0.7:
                blob[:8] = struct.pack("<Q", rng.choice((0, 1, n - 8, n + 8, n + 1, 1 << 20, (1 << 64) - 1, rng.randrange(1 << 16))))
            elif how < 0.8:
                del blob[rng.randrange(len(blob)):]
            elif how < 0.9:
                blob += bytes(rng.randrange(256) for _ in range(rng.randrange(1, 9)))
            else:
                i, j = sorted(rng.sample(range(8, 8 + n), 2))
                blob[i:j] = blob[i:j] * 2
        blob = bytes(blob)
        try:
            ours, meta = weights.loads(blob)
        except weights.WeightFileError:
            rejected += 1
            continue
        accepted += 1
        theirs = st.load(blob)
        assert set(theirs) == set(ours) and all((theirs[k] == ours[k]).all() for k in ours)
    assert rejected > 3000 and accepted > 100, (accepted, rejected)      # both outcomes occur, so the test can fail


def test_writer_refuses_what_the_reader_would_refuse():
    for bad in ({"A": np.zeros(2, np.float32)}, {"a": np.zeros(2, np.float64)}, {"a": np.zeros((1, 1, 1), np.float32)},
                {"a": np.zeros(0, np.float32)}, {"a": np.array([np.nan], np.float32)}, {"__metadata__": np.zeros(2, np.float32)}):
        with pytest.raises(weights.WeightFileError):
            weights.dumps(bad)
    for meta in ({"a": 1}, {"a": 'x"y'}, {"a": "x\\y"}, {"a": "x\ny"}, {"": "x"}, {"a": "é"}):
        with pytest.raises(weights.WeightFileError):
            weights.dumps({"a": np.zeros(2, np.float32)}, meta)


def test_no_code_loading_anywhere_in_the_package():
    """Nothing that reads a file may reach pickle, eval, exec or a dynamic import."""
    import pathlib
    import re
    root = pathlib.Path(weights.__file__).parent
    banned = re.compile(r"\b(pickle|marshal|torch\.load|np\.load|numpy\.load|eval\(|exec\(|__import__|importlib|subprocess|os\.system)\b")
    for path in root.glob("*.py"):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#", 1)[0]
            assert not banned.search(code), f"{path.name}:{number}: {line.strip()}"
