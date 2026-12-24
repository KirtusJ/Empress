"""Records: how evidence, claims and findings become tokens.

A record is a sequence of segments. Each segment opens with a control token
and every token carries a channel that says where it came from:

    <evidence>  lines supplied as evidence         channel: evidence
    <claim>     the claim and any directive        channel: instruction
    <finding>   what the model writes              channel: output
    <ask> ... <answer> ...                         instruction, then output
    <text>      ordinary prose                     channel: text

Control tokens and channels are placed here, by position, never by reading
the text. Text is encoded with ``Tokenizer.encode``, which cannot return a
control token, so nothing written inside a segment can open or close one or
change its own channel.
"""
from __future__ import annotations

from typing import Iterable, Sequence

from . import tokenizer as tok
from .config import CH_CONTROL, CH_EVIDENCE, CH_INSTRUCTION, CH_OUTPUT, CH_TEXT

MAX_EVIDENCE_LINES = 99


def _one_line(text: str | bytes) -> bytes:
    """Evidence is one line per item: line breaks inside an item become spaces."""
    data = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    return data.replace(b"\r", b" ").replace(b"\n", b" ")


def evidence_bytes(lines: Sequence[str | bytes]) -> bytes:
    if len(lines) > MAX_EVIDENCE_LINES:
        raise ValueError("too many evidence lines")
    return b"".join(b"E%d " % i + _one_line(line) + b"\n" for i, line in enumerate(lines, 1))


class Record:
    """Tokens and their channels, built segment by segment."""

    def __init__(self, tokenizer: tok.Tokenizer):
        self._tok = tokenizer
        self.ids: list[int] = []
        self.channels: list[int] = []

    def control(self, token: int) -> "Record":
        if not tok.is_control(token):
            raise ValueError("not a control token")
        self.ids.append(token)
        self.channels.append(CH_CONTROL)
        return self

    def write(self, data: str | bytes, channel: int) -> "Record":
        data = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        ids = self._tok.encode(data)
        self.ids.extend(ids)
        self.channels.extend([channel] * len(ids))
        return self

    def __len__(self) -> int:
        return len(self.ids)


def claim_prompt(tokenizer: tok.Tokenizer, evidence: Sequence[str | bytes], claim: str | bytes) -> Record:
    """Everything up to and including <finding>: what the model is given."""
    record = Record(tokenizer)
    record.control(tok.EVIDENCE).write(evidence_bytes(evidence), CH_EVIDENCE)
    record.control(tok.CLAIM).write(claim, CH_INSTRUCTION)
    return record.control(tok.FINDING)


def claim_record(tokenizer: tok.Tokenizer, evidence: Sequence[str | bytes], claim: str | bytes, finding: str) -> Record:
    return claim_prompt(tokenizer, evidence, claim).write(finding, CH_OUTPUT).control(tok.EOS)


def ask_prompt(tokenizer: tok.Tokenizer, question: str | bytes) -> Record:
    return Record(tokenizer).control(tok.ASK).write(question, CH_INSTRUCTION).control(tok.ANSWER)


def ask_record(tokenizer: tok.Tokenizer, question: str | bytes, answer: str) -> Record:
    return ask_prompt(tokenizer, question).write(answer, CH_OUTPUT).control(tok.EOS)


def text_prompt(tokenizer: tok.Tokenizer, text: str | bytes) -> Record:
    return Record(tokenizer).control(tok.TEXT).write(text, CH_TEXT)


def parse_finding(text: str) -> tuple[str, list[int]] | None:
    """Read 'SUPPORTED E1 E3' back into a label and line numbers; None if it is not of that form."""
    parts = text.split(" ")
    if not parts or parts[0] not in ("SUPPORTED", "REFUTED", "UNRESOLVED"):
        return None
    cites: list[int] = []
    for part in parts[1:]:
        if len(part) < 2 or part[0] != "E" or not part[1:].isdigit() or part[1] == "0":
            return None
        cites.append(int(part[1:]))
    return parts[0], cites
