"""The prose library: public-domain books, fetched by digest and cleaned.

The texts themselves are not kept in this repository. ``data/library.json``
lists each one with the address it was fetched from and the SHA-256 of the
bytes received, so the same library can be rebuilt and checked.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Iterable

_START = re.compile(r"^\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*$", re.M | re.I)
_END = re.compile(r"^\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG.*$", re.M | re.I)
_OLD_START = re.compile(r"^\*END\*?\s*THE SMALL PRINT.*$", re.M | re.I)
_OLD_END = re.compile(r"^(End of (the |this )?Project Gutenberg.*|\*\*\*\s*END OF.*)$", re.M | re.I)
_SPACES = re.compile(r"[ \t]+")
_PAGE_MARKS = re.compile(r"\{\d+\}|\[v\.\d+ p\.\d+\]")


class LibraryError(ValueError):
    pass


def load_list(path: str) -> list[dict]:
    with open(path, "rb") as handle:
        entries = json.load(handle)
    if not isinstance(entries, list):
        raise LibraryError("library list is not a list")
    return entries


def read_verified(entry: dict, raw_dir: str) -> bytes:
    """The raw bytes of one book, checked against the recorded size and digest."""
    path = os.path.join(raw_dir, f"{int(entry['gutenberg_id'])}.txt")
    with open(path, "rb") as handle:
        raw = handle.read()
    if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise LibraryError(f"book {entry['gutenberg_id']} does not match its recorded digest")
    return raw


def strip_boilerplate(text: str) -> str:
    """Keep only what lies between the distributor's opening and closing notices."""
    start = _START.search(text)
    if start:
        text = text[start.end():]
    else:
        old = _OLD_START.search(text)
        if not old:
            raise LibraryError("no opening notice found")
        text = text[old.end():]
    end = _END.search(text) or _OLD_END.search(text)
    if not end:
        raise LibraryError("no closing notice found")
    return text[:end.start()]


def paragraphs(text: str) -> list[str]:
    """Undo hard line wrapping: one paragraph per item, single spaces within it."""
    out = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        joined = _SPACES.sub(" ", _PAGE_MARKS.sub("", " ".join(line.strip() for line in block.split("\n")))).strip()
        if joined and not joined.startswith("[Illustration"):      # captions of pictures that are not there
            out.append(joined)
    return out


def clean(raw: bytes, encoding: str) -> list[str]:
    codec = {"utf-8": "utf-8", "utf8": "utf-8", "ascii": "ascii", "us-ascii": "ascii", "latin-1": "latin-1",
             "iso-8859-1": "latin-1", "latin1": "latin-1"}.get(encoding.lower())
    if codec is None:
        raise LibraryError(f"unsupported encoding {encoding}")
    text = raw.decode(codec)
    if text.startswith("\ufeff"):
        text = text[1:]
    return paragraphs(strip_boilerplate(text))


def split_library(entries: Iterable[dict], raw_dir: str, held_back: float = 0.02) -> dict[str, bytes]:
    """Three bodies of text.

    train       the training books, less their final paragraphs
    validation  the final ``held_back`` share of each training book
    test        whole books by authors who appear nowhere in training
    """
    parts: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for entry in sorted(entries, key=lambda e: int(e["gutenberg_id"])):
        paras = clean(read_verified(entry, raw_dir), entry["encoding"])
        if entry["split"] == "test":
            parts["test"].extend(paras)
        elif entry["split"] == "train":
            cut = max(1, int(len(paras) * (1 - held_back)))
            parts["train"].extend(paras[:cut])
            parts["validation"].extend(paras[cut:])
        else:
            raise LibraryError(f"unknown split {entry['split']!r}")
    return {name: ("\n".join(paras) + "\n").encode("utf-8") for name, paras in parts.items()}
