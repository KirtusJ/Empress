"""The Empress decoder: reference implementation in PyTorch.

The arithmetic here is specified in docs/ARCHITECTURE.md, and the tensor names
are the names used in a weight file. Parameters are held in one flat table
under those names so that the code can be read against the specification
line by line.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import tokenizer as tok
from .config import CH_EVIDENCE, CH_INSTRUCTION, CH_OUTPUT, CH_TEXT, NORM_EPS, Config

QK_EPS = 1e-6
QK_SCALE_INIT = 10.0
READ_WEIGHT = 0.25


def _key(name: str) -> str:
    return name.replace(".", "__")


class Cache:
    """Keys and values already computed, one pair per block.

    A cache belongs to the network that filled it. Its length is read from its
    contents, so it cannot disagree with them.
    """

    def __init__(self, n_layer: int):
        self.k: list[Optional[torch.Tensor]] = [None] * n_layer
        self.v: list[Optional[torch.Tensor]] = [None] * n_layer
        self.owner: Optional[int] = None

    @property
    def length(self) -> int:
        return 0 if self.k[0] is None else int(self.k[0].shape[2])


class Empress(nn.Module):
    def __init__(self, cfg: Config, seed: int = 0):
        super().__init__()
        self.cfg = cfg
        gen = torch.Generator().manual_seed(seed)
        table = nn.ParameterDict()
        scaled = 0.02 / math.sqrt(2 * cfg.n_layer)
        for name, shape in cfg.shapes().items():
            leaf = name.rsplit(".", 1)[-1]
            if name.endswith("norm"):
                value = torch.ones(shape)
            elif leaf == "scale":
                value = torch.full(shape, QK_SCALE_INIT)
            elif name == "embed.position":
                value = torch.randn(shape, generator=gen) * 0.006
            elif leaf in ("out", "down"):
                value = torch.randn(shape, generator=gen) * scaled
            else:
                value = torch.randn(shape, generator=gen) * 0.02
            table[_key(name)] = nn.Parameter(value)
        self.w = table
        if cfg.pos == "rope":
            half = cfg.d_head // 2
            inv = torch.tensor([cfg.rope_base ** (-2.0 * j / cfg.d_head) for j in range(half)], dtype=torch.float64)
            self.rope_inv = inv
            self._build_rope(cfg.context)

    def p(self, name: str) -> torch.Tensor:
        return self.w[_key(name)]

    # -- pieces ---------------------------------------------------------

    def _norm(self, x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        if self.cfg.norm == "rms":
            return gain * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + NORM_EPS)
        centred = x - x.mean(-1, keepdim=True)
        return gain * centred * torch.rsqrt(centred.pow(2).mean(-1, keepdim=True) + NORM_EPS)

    def _rotate(self, x: torch.Tensor, start: int) -> torch.Tensor:
        """Rotary position: rotate each adjacent pair of features by position * frequency."""
        t = x.shape[-2]
        if start + t > self._rope_cos.shape[0]:
            self._build_rope(start + t)
        cos, sin = self._rope_cos[start:start + t], self._rope_sin[start:start + t]
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)

    def _build_rope(self, length: int) -> None:
        # angles in 64-bit, then rounded to 32-bit, as the specification says
        pos = torch.arange(length, dtype=torch.float64)
        angle = pos[:, None] * self.rope_inv[None, :]
        self._rope_cos, self._rope_sin = angle.cos().to(torch.float32), angle.sin().to(torch.float32)

    def _attend(self, i: int, x: torch.Tensor, first: int, past: int, cache: Optional[Cache]) -> torch.Tensor:
        """Attention for block ``i``. ``first`` is the position of the first new token; ``past`` is how many are cached."""
        cfg = self.cfg
        n, t, d = x.shape
        h, dh = cfg.n_head, cfg.d_head
        qkv = F.linear(self._norm(x, self.p(f"blocks.{i}.attn.norm")), self.p(f"blocks.{i}.attn.qkv"))
        q, k, v = (part.reshape(n, t, h, dh).transpose(1, 2) for part in qkv.split(d, dim=-1))
        if cfg.pos == "rope":
            q, k = self._rotate(q, first), self._rotate(k, first)
        if cfg.qk_norm:
            q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + QK_EPS)
            k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + QK_EPS)
        if cache is not None:
            if cache.k[i] is not None:
                k = torch.cat((cache.k[i], k), dim=2)
                v = torch.cat((cache.v[i], v), dim=2)
            cache.k[i], cache.v[i] = k, v
        scores = q @ k.transpose(-1, -2)
        if cfg.qk_norm:
            scores = scores * self.p(f"blocks.{i}.attn.scale").view(1, h, 1, 1)
        else:
            scores = scores / math.sqrt(dh)
        rows = torch.arange(past, past + t, device=x.device)[:, None]      # index of each query among all keys
        cols = torch.arange(past + t, device=x.device)[None, :]
        scores = scores.masked_fill(cols > rows, float("-inf"))
        mixed = scores.softmax(-1) @ v
        return F.linear(mixed.transpose(1, 2).reshape(n, t, d), self.p(f"blocks.{i}.attn.out"))

    def _mlp(self, i: int, x: torch.Tensor) -> torch.Tensor:
        m = self._norm(x, self.p(f"blocks.{i}.mlp.norm"))
        up = F.linear(m, self.p(f"blocks.{i}.mlp.up"))
        if self.cfg.mlp == "swiglu":
            hidden = F.silu(F.linear(m, self.p(f"blocks.{i}.mlp.gate"))) * up
        else:
            hidden = F.gelu(up, approximate="tanh")
        return F.linear(hidden, self.p(f"blocks.{i}.mlp.down"))

    # -- whole network --------------------------------------------------

    def forward(self, ids: torch.Tensor, channels: Optional[torch.Tensor] = None,
                cache: Optional[Cache] = None, offset: int = 0) -> torch.Tensor:
        """Logits for the next token at every position of ``ids`` (shape [batch, time]).

        With a cache, ``ids`` holds only the new tokens and the cache is extended in place.
        ``offset`` is the position of the first token of the whole sequence; it is 0 in ordinary use.
        """
        cfg = self.cfg
        past = 0
        if cache is not None:
            if cache.owner is None:
                cache.owner = id(self)
            elif cache.owner != id(self):
                raise ValueError("this cache was filled by a different network")
            if len(cache.k) != cfg.n_layer:
                raise ValueError("this cache has the wrong number of blocks")
            past = cache.length
        first = offset + past
        t = ids.shape[1]
        if first < 0 or (cfg.pos == "learned" and first + t > cfg.context):
            raise ValueError("position outside the position table")
        x = F.embedding(ids, self.p("embed.token"))
        if cfg.channels:
            if channels is None:
                raise ValueError("this network needs a channel for every token")
            x = x + F.embedding(channels, self.p("embed.channel"))
        if cfg.pos == "learned":
            x = x + self.p("embed.position")[first:first + t]
        for i in range(cfg.n_layer):
            x = x + self._attend(i, x, first, past, cache)
            x = x + self._mlp(i, x)
        return F.linear(self._norm(x, self.p("final.norm")), self.p("embed.token"))

    def loss(self, ids: torch.Tensor, channels: torch.Tensor) -> torch.Tensor:
        """The training objective over a window of T+1 tokens.

        Three kinds of token are scored, each averaged over its own tokens before the three are added:
        ordinary text; what the model is asked to write (a finding or an answer, and the end token that
        closes it); and, at a quarter of the weight, what it is given to read (evidence, claims and
        questions). Reading is scored lightly because most of it cannot be predicted, but the part that
        can (a name or number that has already appeared) is the same matching that checking relies on.
        """
        prose, written, read = self.losses(ids, channels)
        parts = [part for part in (prose, written) if part is not None]
        if read is not None and READ_WEIGHT:
            parts.append(READ_WEIGHT * read)
        return torch.stack(parts).sum()

    def losses(self, ids: torch.Tensor, channels: torch.Tensor):
        logits = self(ids[:, :-1], channels[:, :-1])
        targets, kinds = ids[:, 1:], channels[:, 1:]
        cost = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), reduction="none").view_as(targets)
        is_prose = kinds == CH_TEXT
        is_written = (kinds == CH_OUTPUT) | (targets == tok.EOS)
        is_read = (kinds == CH_EVIDENCE) | (kinds == CH_INSTRUCTION)
        pick = lambda mask: cost[mask].mean() if bool(mask.any()) else None      # noqa: E731
        return pick(is_prose), pick(is_written), pick(is_read)

    # -- weights --------------------------------------------------------

    def tensors(self) -> dict[str, np.ndarray]:
        return {name: self.p(name).detach().cpu().numpy().astype(np.float32) for name in self.cfg.shapes()}

    def load_tensors(self, tensors: dict[str, np.ndarray]) -> None:
        shapes = self.cfg.shapes()
        if set(tensors) != set(shapes):
            missing, extra = sorted(set(shapes) - set(tensors)), sorted(set(tensors) - set(shapes))
            raise ValueError(f"weights do not match the configuration (missing {missing[:3]}, unexpected {extra[:3]})")
        with torch.no_grad():
            for name, shape in shapes.items():
                array = tensors[name]
                if array.dtype != np.float32 or tuple(array.shape) != shape:
                    raise ValueError(f"tensor {name} has the wrong shape or dtype")
                self.p(name).copy_(torch.from_numpy(array))
