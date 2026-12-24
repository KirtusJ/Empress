"""Hand-made weight files, each with the verdict a reader must reach.

Used by the Python tests and, through ``tools/verify_runtime.py``, by the native
runtime: both readers must give the same verdict on every case.
"""
from __future__ import annotations

import struct

import numpy as np


def container(header: bytes, data: bytes = b"", pad: bool = True, n: int | None = None) -> bytes:
    if pad:
        header = header + b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header) if n is None else n) + header + data


def entry(name: str, dtype: str, shape: list[int], begin: int, end: int) -> str:
    dims = ",".join(str(d) for d in shape)
    return f'"{name}":{{"dtype":"{dtype}","shape":[{dims}],"data_offsets":[{begin},{end}]}}'


F4 = np.arange(4, dtype="<f4").tobytes()            # 16 bytes: one F32 tensor of 4 values
I2 = np.array([7, 9], dtype="<i4").tobytes()        # 8 bytes: one I32 tensor of 2 values
GOOD = "{" + entry("a", "F32", [2, 2], 0, 16) + "," + entry("b.c", "I32", [2], 16, 24) + "}"
assert len(GOOD) % 8 != 0, "the padding cases need a header that requires padding"


def cases() -> list[tuple[str, bytes, bool]]:
    """(name, file bytes, whether a reader must accept it)."""
    out: list[tuple[str, bytes, bool]] = []

    def add(name: str, blob: bytes, ok: bool = False) -> None:
        out.append((name, blob, ok))

    data = F4 + I2
    add("valid two tensors", container(GOOD.encode(), data), True)
    add("valid with metadata", container(('{"__metadata__":{"a":"1","b":"x y"},' + GOOD[1:]).encode(), data), True)
    add("valid one vector", container(("{" + entry("v", "F32", [4], 0, 16) + "}").encode(), F4), True)
    add("valid no tensors", container(b"{}"), True)

    add("empty file", b"")
    for k in (1, 7):
        add(f"{k} bytes", b"\x00" * k)
    add("length field only", struct.pack("<Q", 0))
    add("header length 1", container(b"{", pad=False))
    add("header length over the limit", struct.pack("<Q", (1 << 20) + 8) + b"{}")
    add("header length 100000001", struct.pack("<Q", 100_000_001) + b"{}")
    add("header length 2^63", struct.pack("<Q", 1 << 63) + b"{}")
    add("header length 2^64-1", struct.pack("<Q", (1 << 64) - 1) + b"{}")
    add("header length one more than present", container(GOOD.encode(), data, n=len(GOOD) + (-len(GOOD) % 8) + 1 + len(data)))
    add("header runs to end of file and beyond", container(b"{}      ", n=9))
    add("header not an object: array", container(b"[]"))
    add("header not an object: string", container(b'"a"'))
    add("header starts with a space", container((" " + GOOD).encode(), data))
    add("header starts with a byte order mark", container(b"\xef\xbb\xbf" + GOOD.encode(), data))
    add("non-ASCII byte in a name", container(GOOD.replace('"a"', '"\xe9"').encode("latin-1"), data))
    add("invalid UTF-8", container(GOOD.encode().replace(b'"a"', b'"\xff"'), data))
    add("padding with NUL", container(GOOD.encode() + b"\x00" * (-len(GOOD) % 8), data, pad=False))
    add("padding with tab", container(GOOD.encode() + b"\t" * (-len(GOOD) % 8), data, pad=False))
    add("padding with newline", container(GOOD.encode() + b"\n" * (-len(GOOD) % 8), data, pad=False))
    add("unpadded header", container(GOOD.encode(), data, pad=False))
    add("eight spaces too many", container(GOOD.encode() + b" " * (-len(GOOD) % 8 + 8), data, pad=False))
    add("trailing second value", container((GOOD + "{}").encode(), data))
    add("trailing comma", container((GOOD[:-1] + ",}").encode(), data))
    add("comment", container((GOOD[:-1] + "/*x*/}").encode(), data))
    add("space after colon", container(GOOD.replace('"dtype":', '"dtype": ').encode(), data))
    add("space after comma", container(GOOD.replace("},", "}, ").encode(), data))
    add("newline inside", container(GOOD.replace("},", "},\n").encode(), data))
    add("deep nesting", container(b"[" * 100_000 + b"]" * 100_000))
    add("deep object nesting", container(b'{"a":' * 50_000 + b"1" + b"}" * 50_000))

    add("duplicate tensor name", container(("{" + entry("a", "F32", [2, 2], 0, 16) + "," + entry("a", "F32", [2, 2], 0, 16) + "}").encode(), F4))
    add("duplicate tensor name, second range", container(("{" + entry("a", "F32", [4], 0, 16) + "," + entry("a", "F32", [4], 16, 32) + "}").encode(), F4 + F4))
    add("duplicate name through an escape", container(("{" + entry("a", "F32", [4], 0, 16) + "," + entry("\\u0061", "F32", [4], 16, 32) + "}").encode(), F4 + F4))
    add("escape in a name", container(("{" + entry("\\u0061", "F32", [4], 0, 16) + "}").encode(), F4))
    add("two metadata members", container(('{"__metadata__":{"a":"1"},"__metadata__":{"b":"2"},' + GOOD[1:]).encode(), data))
    add("duplicate metadata key", container(('{"__metadata__":{"a":"1","a":"2"},' + GOOD[1:]).encode(), data))
    add("metadata keys out of order", container(('{"__metadata__":{"b":"1","a":"2"},' + GOOD[1:]).encode(), data))
    add("metadata after tensors", container((GOOD[:-1] + ',"__metadata__":{"a":"1"}}').encode(), data))
    add("empty metadata object", container(('{"__metadata__":{},' + GOOD[1:]).encode(), data))
    add("metadata null", container(('{"__metadata__":null,' + GOOD[1:]).encode(), data))
    add("metadata is a list", container(('{"__metadata__":[],' + GOOD[1:]).encode(), data))
    for label, value in (("integer", "1"), ("null", "null"), ("list", "[]"), ("object", "{}"), ("true", "true")):
        add(f"metadata value is {label}", container(('{"__metadata__":{"a":' + value + "}," + GOOD[1:]).encode(), data))
    add("metadata value with an escape", container(('{"__metadata__":{"a":"x\\ny"},' + GOOD[1:]).encode(), data))
    add("metadata value with a control character", container(('{"__metadata__":{"a":"x\ty"},' + GOOD[1:]).encode(), data))
    add("empty metadata key", container(('{"__metadata__":{"":"1"},' + GOOD[1:]).encode(), data))

    one = lambda body: container(("{" + body + "}").encode(), F4)     # noqa: E731
    add("missing dtype", one('"a":{"shape":[4],"data_offsets":[0,16]}'))
    add("missing shape", one('"a":{"dtype":"F32","data_offsets":[0,16]}'))
    add("missing offsets", one('"a":{"dtype":"F32","shape":[4]}'))
    add("unknown member", one('"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16],"x":1}'))
    add("members reordered", one('"a":{"shape":[4],"dtype":"F32","data_offsets":[0,16]}'))
    add("duplicate member", one('"a":{"dtype":"F32","dtype":"F32","shape":[4],"data_offsets":[0,16]}'))
    add("entry is a list", one('"a":["F32",[4],[0,16]]'))
    for dtype in ("U128", "f32", "F64", "F16", "BOOL", "U8", "I64", ""):
        add(f"dtype {dtype or 'empty'}", one(entry("a", dtype, [4], 0, 16)))
    add("dtype not a string", one('"a":{"dtype":32,"shape":[4],"data_offsets":[0,16]}'))
    for label, shape in (("-4", "[-4]"), ("-0", "[-0]"), ("4.0", "[4.0]"), ("4e0", "[4e0]"), ("string", '["4"]'), ("leading zero", "[04]"),
                         ("2^64", "[18446744073709551616]"), ("zero", "[0]"), ("empty", "[]"), ("three dims", "[2,2,1]"), ("null", "[null]"),
                         ("nested", "[[4]]"), ("not a list", "4"), ("true", "[true]"), ("plus sign", "[+4]"), ("huge digits", "[" + "9" * 5000 + "]")):
        add(f"shape {label}", one(f'"a":{{"dtype":"F32","shape":{shape},"data_offsets":[0,16]}}'))
    add("zero rows", one(entry("a", "F32", [0, 4], 0, 0)))
    for label, offsets in (("one element", "[16]"), ("three elements", "[0,16,16]"), ("negative", "[-1,15]"), ("fraction", "[0,16.0]"),
                           ("string", '["0","16"]'), ("leading zero", "[00,16]"), ("not a list", "16")):
        add(f"offsets {label}", one(f'"a":{{"dtype":"F32","shape":[4],"data_offsets":{offsets}}}'))
    add("byte size mismatch", one(entry("a", "F32", [3], 0, 16)))
    add("three bytes for a float", container(("{" + entry("a", "F32", [1], 0, 3) + "}").encode(), b"\x00\x00\x00"))
    add("end before begin", one(entry("a", "F32", [4], 16, 0)))
    add("first offset not zero", container(("{" + entry("a", "F32", [4], 4, 20) + "}").encode(), b"\x00" * 4 + F4))
    add("shape product overflow 2^32 x 2^32", one(entry("a", "F32", [4294967296, 4294967296], 0, 16)))
    add("shape product wraps to the right size", one(entry("a", "F32", [2147483647, 2147483647], 0, 16)))
    add("dimension 2^31", one(entry("a", "F32", [2147483648], 0, 16)))
    add("end beyond the file", one(entry("a", "F32", [8], 0, 32)))
    add("huge declared size in a small file", one(entry("a", "F32", [2147483647], 0, 8589934588)))
    two = lambda e1, e2, d: container(("{" + e1 + "," + e2 + "}").encode(), d)     # noqa: E731
    add("gap between tensors", two(entry("a", "F32", [4], 0, 16), entry("b", "F32", [4], 17, 33), F4 + b"\x00" + F4))
    add("overlap between tensors", two(entry("a", "F32", [4], 0, 16), entry("b", "F32", [4], 15, 31), F4 + F4[:15]))
    add("two names for one range", two(entry("a", "F32", [4], 0, 16), entry("b", "F32", [4], 0, 16), F4))
    add("tensors out of name order", two(entry("b", "F32", [4], 0, 16), entry("a", "F32", [4], 16, 32), F4 + F4))
    add("names in order, data out of order", two(entry("a", "F32", [4], 16, 32), entry("b", "F32", [4], 0, 16), F4 + F4))
    add("integer tensor before float tensor", two(entry("a", "I32", [2], 0, 8), entry("b", "F32", [4], 8, 24), I2 + F4))
    add("one trailing byte", container(GOOD.encode(), data + b"\x00"))
    add("appended archive", container(GOOD.encode(), data + b"PK\x03\x04" + b"\x00" * 26))
    add("truncated by one byte", container(GOOD.encode(), data[:-1]))
    add("no tensors but data present", container(b"{}", b"\x00" * 8))
    for label, value in (("NaN", np.nan), ("infinity", np.inf), ("minus infinity", -np.inf), ("oversized", 1e7)):
        add(f"float {label}", container(("{" + entry("a", "F32", [4], 0, 16) + "}").encode(), np.array([0, 1, value, 2], dtype="<f4").tobytes()))
    add("float at the limit", container(("{" + entry("a", "F32", [4], 0, 16) + "}").encode(), np.array([0, 1e6, -1e6, 2], dtype="<f4").tobytes()), True)
    for name in ("A", "a b", "a-b", "", "a" * 65, "a/b", "a\\\\b"):
        add(f"name {name[:8]!r}", one(entry(name, "F32", [4], 0, 16)))
    add("name of 64 characters", one(entry("a" * 64, "F32", [4], 0, 16)), True)
    add("name with dots and digits", one(entry("blocks.0.attn_1", "F32", [4], 0, 16)), True)
    add("name of dots only", one(entry("..", "F32", [4], 0, 16)), True)      # names are labels and are never used as paths
    return out
