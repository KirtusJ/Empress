"""Training. One recipe for every network that is compared.

The optimiser settings are the predecessor's own: AdamW with betas (0.9, 0.95),
weight decay 0.1 on matrices and none on gains, a linear warm-up, cosine decay
to 12% of the peak rate, and gradient clipping at 1.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from typing import Callable, Optional

import numpy as np
import torch

from . import data
from .config import Config
from .model import Empress


def digest_of(model: Empress) -> str:
    h = hashlib.sha256()
    for name, array in sorted(model.tensors().items()):
        h.update(name.encode())
        h.update(np.ascontiguousarray(array, dtype="<f4").tobytes())
    return h.hexdigest()


def fit(cfg: Config, tokenizer, prose: data.Prose, *, seed: int, steps: int, batch: int = 16, peak_lr: float = 0.002,
        threads: int = 1, checkpoints: tuple[float, ...] = (1.0,), measure: Optional[Callable[[Empress], dict]] = None,
        log: Optional[Callable[[str], None]] = None, p_text: float = 0.5) -> tuple[Empress, dict]:
    """Train one network. Returns it with a record of the run.

    The data order depends only on ``seed``; the initial weights depend on ``seed`` and the configuration.
    """
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = Empress(cfg, seed=seed)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    plain = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": plain, "weight_decay": 0.0}],
                            lr=peak_lr, betas=(0.9, 0.95))
    warm = max(1, min(140, steps // 10))
    stream = data.batches(tokenizer, prose, 1000 + seed, batch, cfg.context, p_text)
    marks = sorted({max(1, round(steps * f)) for f in checkpoints})
    record: dict = {"config": cfg.to_metadata(), "parameters": cfg.n_params(), "seed": seed, "data_seed": 1000 + seed, "steps": steps,
                    "batch": batch, "peak_lr": peak_lr, "warmup": warm, "threads": threads, "torch": torch.__version__,
                    "measurements": {}, "loss": []}
    started = time.monotonic()
    spent_measuring = 0.0
    running = 0.0
    for step in range(1, steps + 1):
        progress = max(0.0, (step - warm) / max(1, steps - warm))
        rate = peak_lr * min(step / warm, 1.0) * (0.12 + 0.88 * (1 + math.cos(math.pi * progress)) / 2)
        for group in opt.param_groups:
            group["lr"] = rate
        ids, channels = next(stream)
        loss = model.loss(torch.from_numpy(ids), torch.from_numpy(channels))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        running += loss.item()
        if step % 100 == 0:
            record["loss"].append([step, running / 100])
            if log:
                log(f"step {step}/{steps} loss {running / 100:.4f} {time.monotonic() - started - spent_measuring:.0f}s")
            running = 0.0
        if step in marks and measure is not None:
            t0 = time.monotonic()
            record["measurements"][str(step)] = measure(model)
            spent_measuring += time.monotonic() - t0
    record["train_seconds"] = time.monotonic() - started - spent_measuring
    record["seconds_per_step"] = record["train_seconds"] / steps
    record["weights_sha256"] = digest_of(model)
    return model, record


def write_json(path: str, value) -> None:
    pending = path + ".pending"
    with open(pending, "w", encoding="ascii") as handle:
        json.dump(value, handle, indent=1, sort_keys=True)
        handle.write("\n")
    os.replace(pending, path)
