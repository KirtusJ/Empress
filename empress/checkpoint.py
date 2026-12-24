"""A checkpoint: one weight file holding the network, its configuration and its tokenizer."""
from __future__ import annotations

import hashlib
import os

import numpy as np

from . import weights
from .config import Config
from .tokenizer import FIRST_MERGE, Tokenizer

FORMAT = "empress-checkpoint/1"
MERGES = "tokenizer.merges"


def pack(cfg: Config, tensors: dict[str, np.ndarray], tokenizer: Tokenizer, notes: dict[str, str] | None = None) -> bytes:
    if tokenizer.vocab_size != cfg.vocab_size:
        raise ValueError("tokenizer and network disagree about the vocabulary size")
    if not tokenizer.merges:
        raise ValueError("a checkpoint needs at least one merge")
    meta = {"format": FORMAT, **cfg.to_metadata()}
    for key, value in (notes or {}).items():
        if key in meta or not key.startswith("note."):
            raise ValueError("free-form metadata keys must start with 'note.'")
        meta[key] = value
    payload = dict(tensors)
    payload[MERGES] = np.asarray(tokenizer.merges, dtype=np.int32).reshape(-1, 2)
    return weights.dumps(payload, meta)


def unpack(data: bytes) -> tuple[Config, dict[str, np.ndarray], Tokenizer, dict[str, str]]:
    tensors, meta = weights.loads(data)
    if meta.get("format") != FORMAT:
        raise weights.WeightFileError("not an Empress checkpoint")
    notes = {k: v for k, v in meta.items() if k.startswith("note.")}
    fields = {k: v for k, v in meta.items() if k != "format" and not k.startswith("note.")}
    try:
        cfg = Config.from_metadata(fields)
        if set(fields) != set(cfg.to_metadata()):
            raise ValueError("unexpected configuration fields")
    except ValueError as err:
        raise weights.WeightFileError(str(err)) from None
    merges = tensors.pop(MERGES, None)
    if merges is None or merges.dtype != np.int32 or merges.ndim != 2 or merges.shape[1] != 2:
        raise weights.WeightFileError("checkpoint has no valid tokenizer")
    if FIRST_MERGE + merges.shape[0] != cfg.vocab_size:
        raise weights.WeightFileError("tokenizer and network disagree about the vocabulary size")
    try:
        tokenizer = Tokenizer(merges.tolist())
    except ValueError as err:
        raise weights.WeightFileError(str(err)) from None
    shapes = cfg.shapes()
    if set(tensors) != set(shapes):
        raise weights.WeightFileError("tensors do not match the configuration")
    for name, shape in shapes.items():
        if tensors[name].dtype != np.float32 or tuple(tensors[name].shape) != shape:
            raise weights.WeightFileError(f"tensor {name} has the wrong shape or dtype")
    return cfg, tensors, tokenizer, notes


def save(path, cfg, tensors, tokenizer, notes=None) -> str:
    data = pack(cfg, tensors, tokenizer, notes)
    pending = os.fspath(path) + ".pending"
    with open(pending, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pending, path)
    return hashlib.sha256(data).hexdigest()


def load(path):
    if os.stat(path).st_size > weights.MAX_FILE_BYTES:
        raise weights.WeightFileError("file too large")
    with open(path, "rb") as handle:
        return unpack(handle.read(weights.MAX_FILE_BYTES + 1))
