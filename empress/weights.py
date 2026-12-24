"""Weight files: a strict, canonical subset of the safetensors format.

A file is

    8 bytes   N, unsigned little-endian 64-bit: the length of the header
    N bytes   the header: JSON, UTF-8, starting with ``{``, padded with spaces
    the rest  tensor data, little-endian, row-major, back to back

and nothing else. There is no code in the file and nothing here evaluates,
imports or unpickles anything. A file written by this module can be read by
the reference safetensors library; this reader accepts only what this writer
could have produced.

The reader is strict in two ways. First, bounds: every size is checked
against the bytes actually present before anything is allocated. Second,
canonical form: after parsing, the header is written out again and compared
byte for byte with the header in the file. A header with duplicate keys,
stray whitespace, escapes, floats, reordered members or any other alternate
spelling does not survive that comparison and is rejected, so two readers
cannot disagree about what a header means.

Rules beyond the reference format (the Empress profile):

* header at most 1 MiB; at most 4,096 tensors;
* dtypes F32 and I32 only; one or two dimensions, each at least 1;
* names of 1-64 characters from ``a-z 0-9 . _``;
* metadata keys and values are printable ASCII without ``"`` or ``\\``;
* metadata keys sorted; tensors listed in the order of their data,
  F32 before I32 and then by name;
* tensor data starts at offset 0, is contiguous and ends exactly at the end
  of the file;
* F32 values are finite and no larger than 1,000,000 in magnitude.
"""
from __future__ import annotations

import json
import os
import re
import struct
from typing import Mapping

import numpy as np

MAX_HEADER_BYTES = 1 << 20
MAX_TENSORS = 4096
MAX_FILE_BYTES = 1 << 32
MAX_ABS_VALUE = 1.0e6
_DTYPES = {"F32": np.dtype("<f4"), "I32": np.dtype("<i4")}
_DTYPE_ORDER = {"F32": 0, "I32": 1}
_NAME = re.compile(r"[a-z0-9._]{1,64}\Z")
_TEXT = re.compile(r"[\x20\x21\x23-\x5b\x5d-\x7e]{0,4096}\Z")
_MAX_DIM = 1 << 31


class WeightFileError(ValueError):
    """The bytes are not a weight file this reader accepts."""


def _encode_header(metadata: Mapping[str, str], entries: list[tuple[str, str, tuple[int, ...], int, int]]) -> bytes:
    """The one canonical spelling of a header."""
    parts: list[str] = []
    if metadata:
        inner = ",".join(f'"{k}":"{metadata[k]}"' for k in sorted(metadata))
        parts.append('"__metadata__":{' + inner + "}")
    for name, dtype, shape, begin, end in entries:
        dims = ",".join(str(d) for d in shape)
        parts.append(f'"{name}":{{"dtype":"{dtype}","shape":[{dims}],"data_offsets":[{begin},{end}]}}')
    raw = ("{" + ",".join(parts) + "}").encode("ascii")
    return raw + b" " * (-len(raw) % 8)


def _check_metadata(metadata: Mapping[str, str]) -> None:
    for key, value in metadata.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise WeightFileError("metadata keys and values must be strings")
        if not key or not _TEXT.match(key) or not _TEXT.match(value):
            raise WeightFileError(f"metadata entry {key!r} uses characters outside the profile")


def dumps(tensors: Mapping[str, np.ndarray], metadata: Mapping[str, str] | None = None) -> bytes:
    """Serialise tensors and metadata to the bytes of a weight file."""
    metadata = dict(metadata or {})
    _check_metadata(metadata)
    if len(tensors) > MAX_TENSORS:
        raise WeightFileError("too many tensors")
    items = []
    for name, array in tensors.items():
        if not isinstance(name, str) or not _NAME.match(name) or name == "__metadata__":
            raise WeightFileError(f"tensor name {name!r} is outside the profile")
        array = np.asarray(array)
        if array.dtype == np.float32:
            dtype = "F32"
        elif array.dtype == np.int32:
            dtype = "I32"
        else:
            raise WeightFileError(f"tensor {name!r} has dtype {array.dtype}; only float32 and int32 are stored")
        if array.ndim not in (1, 2) or any(d < 1 for d in array.shape):
            raise WeightFileError(f"tensor {name!r} has shape {array.shape}; one or two non-empty dimensions required")
        if dtype == "F32" and not (np.isfinite(array).all() and np.abs(array).max() <= MAX_ABS_VALUE):
            raise WeightFileError(f"tensor {name!r} holds a non-finite or oversized value")
        items.append((name, dtype, array))
    items.sort(key=lambda it: (_DTYPE_ORDER[it[1]], it[0]))
    entries, chunks, offset = [], [], 0
    for name, dtype, array in items:
        data = np.ascontiguousarray(array, dtype=_DTYPES[dtype]).tobytes()
        entries.append((name, dtype, tuple(int(d) for d in array.shape), offset, offset + len(data)))
        chunks.append(data)
        offset += len(data)
    header = _encode_header(metadata, entries)
    if len(header) > MAX_HEADER_BYTES:
        raise WeightFileError("header too large")
    return struct.pack("<Q", len(header)) + header + b"".join(chunks)


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise WeightFileError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _reject_constant(text):
    raise WeightFileError(f"{text} is not allowed in a header")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def loads(buffer: bytes) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Parse the bytes of a weight file. Raises ``WeightFileError`` on anything irregular."""
    if not isinstance(buffer, (bytes, bytearray, memoryview)):
        raise TypeError("loads takes bytes")
    buffer = bytes(buffer)
    total = len(buffer)
    if total > MAX_FILE_BYTES:
        raise WeightFileError("file too large")
    if total < 8:
        raise WeightFileError("file shorter than its length field")
    (n,) = struct.unpack_from("<Q", buffer, 0)
    if n > MAX_HEADER_BYTES:
        raise WeightFileError("header too large")
    if n < 2 or 8 + n > total:
        raise WeightFileError("header length does not fit the file")
    raw = buffer[8:8 + n]
    if raw[:1] != b"{":
        raise WeightFileError("header does not start with an object")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise WeightFileError("header is not ASCII") from None
    try:
        parsed = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant,
                            parse_float=_reject_constant)
    except WeightFileError:
        raise
    except (ValueError, RecursionError):
        raise WeightFileError("header is not valid JSON") from None
    if not isinstance(parsed, dict):
        raise WeightFileError("header is not an object")
    metadata = parsed.pop("__metadata__", {})
    if not isinstance(metadata, dict):
        raise WeightFileError("metadata is not an object")
    _check_metadata(metadata)
    if len(parsed) > MAX_TENSORS:
        raise WeightFileError("too many tensors")
    data_len = total - 8 - n
    entries = []
    for name, info in parsed.items():
        if not _NAME.match(name):
            raise WeightFileError(f"tensor name {name!r} is outside the profile")
        if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
            raise WeightFileError(f"tensor {name!r} has the wrong fields")
        dtype, shape, offsets = info["dtype"], info["shape"], info["data_offsets"]
        if dtype not in _DTYPES:
            raise WeightFileError(f"tensor {name!r} has an unsupported dtype")
        if not isinstance(shape, list) or len(shape) not in (1, 2) or not all(_is_int(d) and 1 <= d < _MAX_DIM for d in shape):
            raise WeightFileError(f"tensor {name!r} has an invalid shape")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(_is_int(o) and 0 <= o <= data_len for o in offsets):
            raise WeightFileError(f"tensor {name!r} has invalid offsets")
        count = 1
        for d in shape:
            count *= d
        if offsets[1] - offsets[0] != count * 4:
            raise WeightFileError(f"tensor {name!r}: shape and offsets disagree")
        entries.append((name, dtype, tuple(shape), offsets[0], offsets[1]))
    entries.sort(key=lambda e: (_DTYPE_ORDER[e[1]], e[0]))
    position = 0
    for name, _, _, begin, end in entries:
        if begin != position:
            raise WeightFileError(f"tensor {name!r} does not start where the previous one ends")
        position = end
    if position != data_len:
        raise WeightFileError("tensor data does not cover the file exactly")
    if _encode_header(metadata, entries) != raw:
        raise WeightFileError("header is not in canonical form")
    tensors: dict[str, np.ndarray] = {}
    base = 8 + n
    for name, dtype, shape, begin, end in entries:
        array = np.frombuffer(buffer, dtype=_DTYPES[dtype], count=(end - begin) // 4, offset=base + begin)
        array = array.reshape(shape).copy()
        if dtype == "F32" and not (np.isfinite(array).all() and np.abs(array).max() <= MAX_ABS_VALUE):
            raise WeightFileError(f"tensor {name!r} holds a non-finite or oversized value")
        tensors[name] = array
    return tensors, dict(metadata)


def save(path: str | os.PathLike, tensors: Mapping[str, np.ndarray], metadata: Mapping[str, str] | None = None) -> None:
    """Write a weight file, replacing ``path`` only once the bytes are complete."""
    data = dumps(tensors, metadata)
    pending = os.fspath(path) + ".pending"
    with open(pending, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pending, path)


def load(path: str | os.PathLike) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Read a weight file from disk."""
    size = os.stat(path).st_size
    if size > MAX_FILE_BYTES:
        raise WeightFileError("file too large")
    with open(path, "rb") as handle:
        return loads(handle.read(MAX_FILE_BYTES + 1))
