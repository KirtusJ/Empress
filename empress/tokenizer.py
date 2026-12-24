"""Byte-pair tokenizer with control tokens that text cannot reach.

Identifiers 0-255 are the bytes themselves. Identifiers 256-271 are control
tokens: they mark structure, carry no bytes, and are placed only by the code
that assembles a record (see ``records.py``). Identifiers from 272 upward are
merges of two earlier byte-carrying tokens.

``encode`` takes bytes and returns only byte and merge identifiers, so no
input, whatever it spells, can produce a control token. ``decode`` returns the
original bytes exactly.

The input is first cut into pieces, and merges never cross a piece boundary:

* an optional single space followed by a run of at most ``MAX_RUN`` letters,
  where a letter is A-Z, a-z or any byte from 0x80 upward;
* otherwise one byte on its own. Every digit, punctuation mark, newline and
  control character is therefore always a single token.

The run limit bounds the work per piece, so encoding time is linear in the
input length whatever the input contains.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Iterator, Sequence

N_BYTES = 256
N_CONTROL = 16
FIRST_MERGE = N_BYTES + N_CONTROL
MAX_RUN = 24
MAX_VOCAB = 65536

PAD, BOS, EOS, TEXT, EVIDENCE, CLAIM, FINDING, ASK, ANSWER = range(N_BYTES, N_BYTES + 9)
CONTROL_NAMES = (
    "pad", "bos", "eos", "text", "evidence", "claim", "finding", "ask", "answer",
    "reserved9", "reserved10", "reserved11", "reserved12", "reserved13", "reserved14", "reserved15",
)
assert len(CONTROL_NAMES) == N_CONTROL

_SPACE = 0x20


def is_letter(b: int) -> bool:
    return 65 <= b <= 90 or 97 <= b <= 122 or b >= 128


def is_control(token: int) -> bool:
    return N_BYTES <= token < FIRST_MERGE


def pieces(data: bytes) -> Iterator[bytes]:
    """Cut ``data`` into the pieces within which merges may apply."""
    i, n = 0, len(data)
    while i < n:
        j = i
        if data[j] == _SPACE and j + 1 < n and is_letter(data[j + 1]):
            j += 1
        if is_letter(data[j]):
            end = min(n, j + MAX_RUN)
            while j < end and is_letter(data[j]):
                j += 1
            yield data[i:j]
            i = j
        else:
            yield data[i:i + 1]
            i += 1


def _merge(seq: list[int], a: int, b: int, new: int) -> list[int]:
    out: list[int] = []
    i, n = 0, len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


class Tokenizer:
    """A fixed list of merges. Immutable after construction."""

    def __init__(self, merges: Sequence[Sequence[int]]):
        if len(merges) > MAX_VOCAB - FIRST_MERGE:
            raise ValueError("too many merges")
        self._bytes: list[bytes] = [bytes([i]) for i in range(N_BYTES)] + [b""] * N_CONTROL
        self._rank: dict[tuple[int, int], int] = {}
        clean: list[tuple[int, int]] = []
        for new, pair in enumerate(merges, FIRST_MERGE):
            if len(pair) != 2:
                raise ValueError("a merge is a pair")
            a, b = int(pair[0]), int(pair[1])
            for t in (a, b):
                if not 0 <= t < new or is_control(t):
                    raise ValueError(f"merge {new} refers to an invalid token {t}")
            if (a, b) in self._rank:
                raise ValueError(f"merge {new} repeats an earlier pair")
            joined = self._bytes[a] + self._bytes[b]
            if len(joined) > MAX_RUN + 1:
                raise ValueError(f"merge {new} is longer than a piece can be")
            self._rank[(a, b)] = new
            self._bytes.append(joined)
            clean.append((a, b))
        self.merges: tuple[tuple[int, int], ...] = tuple(clean)
        self._cache: dict[bytes, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self._bytes)

    def token_bytes(self, token: int) -> bytes:
        if not 0 <= token < len(self._bytes):
            raise ValueError(f"token {token} is outside the vocabulary")
        return self._bytes[token]

    def _encode_piece(self, piece: bytes) -> tuple[int, ...]:
        hit = self._cache.get(piece)
        if hit is not None:
            return hit
        seq = list(piece)
        rank = self._rank
        while len(seq) > 1:
            best = None
            for pair in zip(seq, seq[1:]):
                r = rank.get(pair)
                if r is not None and (best is None or r < best[0]):
                    best = (r, pair[0], pair[1])
            if best is None:
                break
            seq = _merge(seq, best[1], best[2], best[0])
        out = tuple(seq)
        if len(self._cache) >= 200_000:
            self._cache.clear()
        self._cache[piece] = out
        return out

    def encode(self, data: bytes) -> list[int]:
        """Bytes to tokens. Never returns a control token."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("encode takes bytes; encode text as UTF-8 first")
        data = bytes(data)
        out: list[int] = []
        for piece in pieces(data):
            if len(piece) == 1:
                out.append(piece[0])
            else:
                out.extend(self._encode_piece(piece))
        return out

    def decode(self, tokens: Iterable[int]) -> bytes:
        """Tokens to bytes. Control tokens contribute nothing."""
        return b"".join(self.token_bytes(int(t)) for t in tokens)

    def render(self, tokens: Iterable[int]) -> str:
        """A readable form for people, with control tokens shown by name. Not reversible."""
        parts: list[str] = []
        for t in tokens:
            t = int(t)
            if is_control(t):
                parts.append(f"<{CONTROL_NAMES[t - N_BYTES]}>")
            else:
                parts.append(self.token_bytes(t).decode("utf-8", errors="backslashreplace"))
        return "".join(parts)


def train(documents: Iterable[bytes], vocab_size: int) -> Tokenizer:
    """Learn merges from ``documents`` until the vocabulary reaches ``vocab_size``.

    The most frequent adjacent pair is merged at each step. Ties go to the
    pair with the smallest identifiers, so the result depends only on the
    multiset of pieces, not on their order.
    """
    if not FIRST_MERGE <= vocab_size <= MAX_VOCAB:
        raise ValueError("vocabulary size out of range")
    freq: Counter[bytes] = Counter()
    for doc in documents:
        for piece in pieces(doc):
            if len(piece) > 1:
                freq[piece] += 1
    words = [list(w) for w in freq]
    counts = list(freq.values())
    pair_count: Counter[tuple[int, int]] = Counter()
    where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)

    def account(i: int, sign: int) -> None:
        w = words[i]
        for pair in zip(w, w[1:]):
            pair_count[pair] += sign * counts[i]
            if sign > 0:
                where[pair].add(i)
        if sign < 0:
            for pair in set(zip(w, w[1:])):
                where[pair].discard(i)

    for i in range(len(words)):
        account(i, +1)
    merges: list[tuple[int, int]] = []
    byte_len = [1] * N_BYTES + [0] * N_CONTROL
    for new in range(FIRST_MERGE, vocab_size):
        best_n, best_pair = 0, None
        for pair, n in pair_count.items():
            if n > best_n or (n == best_n and n > 0 and pair < best_pair):
                if byte_len[pair[0]] + byte_len[pair[1]] <= MAX_RUN + 1:
                    best_n, best_pair = n, pair
        if best_pair is None or best_n < 2:
            break
        a, b = best_pair
        merges.append((a, b))
        byte_len.append(byte_len[a] + byte_len[b])
        for i in list(where[best_pair]):
            account(i, -1)
            words[i] = _merge(words[i], a, b, new)
            account(i, +1)
        del pair_count[best_pair]
        where.pop(best_pair, None)
    return Tokenizer(merges)
