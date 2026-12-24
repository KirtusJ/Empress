"""A third implementation of the network, written from docs/ARCHITECTURE.md alone.

Plain loops over positions and heads in 64-bit floating point with NumPy. It is
slow and is used only to check the reference implementation and the native
runtime against the written specification.
"""
from __future__ import annotations

import math

import numpy as np


def norm(x, gain, kind):
    eps = 0.00001
    if kind == "rms":
        return gain * x / math.sqrt(float(np.mean(x * x)) + eps)
    centred = x - np.mean(x)
    return gain * centred / math.sqrt(float(np.mean(centred * centred)) + eps)


def gelu(z):
    return 0.5 * z * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (z + 0.044715 * z ** 3)))


def silu(z):
    return z / (1.0 + np.exp(-z))


def forward(cfg: dict, w: dict, ids, channels=None):
    """Logits at every position. ``cfg`` is the checkpoint metadata as strings; ``w`` maps tensor names to arrays."""
    d, layers, heads = int(cfg["d_model"]), int(cfg["n_layer"]), int(cfg["n_head"])
    dh = d // heads
    w = {k: np.asarray(v, dtype=np.float64) for k, v in w.items()}
    x = []
    for t, token in enumerate(ids):
        v = w["embed.token"][token].copy()
        if int(cfg["channels"]):
            v += w["embed.channel"][channels[t]]
        if cfg["pos"] == "learned":
            v += w["embed.position"][t]
        x.append(v)
    T = len(ids)
    for i in range(layers):
        p = f"blocks.{i}."
        q, k, v = [], [], []
        for t in range(T):
            u = w[p + "attn.qkv"] @ norm(x[t], w[p + "attn.norm"], cfg["norm"])
            qt, kt, vt = u[:d].copy(), u[d:2 * d].copy(), u[2 * d:].copy()
            for h in range(heads):
                for part in (qt, kt):
                    if cfg["pos"] == "rope":
                        for j in range(dh // 2):
                            a = t * float(cfg["rope_base"]) ** (-2.0 * j / dh)
                            c, s = np.float64(np.float32(math.cos(a))), np.float64(np.float32(math.sin(a)))
                            e, o = part[h * dh + 2 * j], part[h * dh + 2 * j + 1]
                            part[h * dh + 2 * j], part[h * dh + 2 * j + 1] = e * c - o * s, e * s + o * c
                    if int(cfg["qk_norm"]):
                        seg = part[h * dh:(h + 1) * dh]
                        seg /= math.sqrt(float(np.sum(seg * seg)) + 0.000001)
            q.append(qt), k.append(kt), v.append(vt)
        mixed = []
        for t in range(T):
            o = np.zeros(d)
            for h in range(heads):
                sl = slice(h * dh, (h + 1) * dh)
                scores = np.array([float(q[t][sl] @ k[s][sl]) for s in range(t + 1)])
                scores = scores * w[p + "attn.scale"][h] if int(cfg["qk_norm"]) else scores / math.sqrt(dh)
                weights = np.exp(scores - scores.max())
                weights /= weights.sum()
                o[sl] = sum(weights[s] * v[s][sl] for s in range(t + 1))
            mixed.append(w[p + "attn.out"] @ o)
        x = [x[t] + mixed[t] for t in range(T)]
        for t in range(T):
            m = norm(x[t], w[p + "mlp.norm"], cfg["norm"])
            up = w[p + "mlp.up"] @ m
            hidden = silu(w[p + "mlp.gate"] @ m) * up if cfg["mlp"] == "swiglu" else gelu(up)
            x[t] = x[t] + w[p + "mlp.down"] @ hidden
    return np.stack([w["embed.token"] @ norm(x[t], w["final.norm"], cfg["norm"]) for t in range(T)])
