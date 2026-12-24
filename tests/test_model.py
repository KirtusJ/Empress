"""The network: counts, causality, cached decoding, and agreement with the written specification."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import golden
from empress import checkpoint, weights
from empress.config import SIZES, Config, empress_network, predecessor_network
from empress.model import Cache, Empress

VARIANTS = {
    "empress": empress_network(vocab_size=300, context=48),
    "no channel": empress_network(vocab_size=300, context=48, channels=0),
    "predecessor": predecessor_network(vocab_size=300, context=48),
    "learned positions": empress_network(vocab_size=300, context=48, pos="learned"),
    "gelu": empress_network(vocab_size=300, context=48, mlp="gelu", d_ff=384),
    "no qk norm": empress_network(vocab_size=300, context=48, qk_norm=False),
    "layer norm": empress_network(vocab_size=300, context=48, norm="layer"),
}


def lively(cfg: Config, seed: int = 0) -> Empress:
    """A network whose weights are large enough for every part to matter to the output."""
    model = Empress(cfg, seed=seed)
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name in cfg.shapes():
            p = model.p(name)
            if p.ndim == 2:
                p.copy_(torch.randn(p.shape, generator=gen) * (0.4 if name.startswith("embed") else 0.12))
            else:
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=gen) if "norm" in name else 6.0 + torch.rand(p.shape, generator=gen) * 6)
    return model.eval()


def inputs(cfg: Config, t: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, cfg.vocab_size, (2, t), generator=gen), torch.randint(0, 8, (2, t), generator=gen)


def test_parameter_counts():
    assert predecessor_network(vocab_size=1280, context=256).n_params() == 853_120, "the predecessor's published count"
    for cfg in VARIANTS.values():
        model = Empress(cfg)
        assert sum(p.numel() for p in model.parameters()) == cfg.n_params()
    assert SIZES["nano"].n_params() == 803_984


@pytest.mark.parametrize("name", VARIANTS)
def test_no_position_sees_the_future(name):
    cfg = VARIANTS[name]
    model = lively(cfg)
    ids, ch = inputs(cfg, 40)
    with torch.no_grad():
        base = model(ids, ch)
        changed = ids.clone()
        changed[:, 25] = (changed[:, 25] + 1) % cfg.vocab_size
        other = model(changed, ch)
    assert torch.equal(base[:, :25], other[:, :25])
    assert (base[:, 25:] - other[:, 25:]).abs().max() > 1e-3


@pytest.mark.parametrize("name", VARIANTS)
def test_cached_decoding_equals_recomputation(name):
    cfg = VARIANTS[name]
    model = lively(cfg)
    ids, ch = inputs(cfg, 48)
    with torch.no_grad():
        whole = model(ids, ch)
        cache, parts = Cache(cfg.n_layer), []
        for a, b in ((0, 1), (1, 2), (2, 9), (9, 10), (10, 31), (31, 48)):
            parts.append(model(ids[:, a:b], ch[:, a:b], cache=cache))
    assert (whole - torch.cat(parts, 1)).abs().max() < 2e-4


def test_cache_check_notices_a_wrong_position():
    """Plant the classic cache fault (positions restart at zero for new tokens) and confirm the comparison sees it."""
    cfg = VARIANTS["empress"]
    model = lively(cfg)
    ids, ch = inputs(cfg, 20)
    with torch.no_grad():
        whole = model(ids, ch)
        cache = Cache(cfg.n_layer)
        first = model(ids[:, :10], ch[:, :10], cache=cache)
        second = model(ids[:, 10:], ch[:, 10:], cache=cache, offset=-10)      # the fault
    assert (whole - torch.cat((first, second), 1)).abs().max() > 1e-2


def test_a_cache_cannot_be_used_with_another_network():
    cfg = VARIANTS["empress"]
    one, two = lively(cfg, seed=1), lively(cfg, seed=2)
    ids, ch = inputs(cfg, 6)
    cache = Cache(cfg.n_layer)
    with torch.no_grad():
        one(ids, ch, cache=cache)
        with pytest.raises(ValueError):
            two(ids, ch, cache=cache)


def test_rotary_positions_are_relative():
    """With rotary positions and no position table, shifting every position by a constant changes nothing."""
    cfg = VARIANTS["empress"]
    model = lively(cfg)
    ids, ch = inputs(cfg, 24)
    with torch.no_grad():
        base = model(ids, ch)
        shifted = model(ids, ch, offset=17)
    assert (base - shifted).abs().max() < 5e-4
    learned = lively(VARIANTS["learned positions"])
    with torch.no_grad():
        assert (learned(ids, ch) - learned(ids, ch, offset=17)).abs().max() > 1e-2, "a position table is not shift-invariant, so the check can fail"


def test_position_table_bounds_length_and_rotary_does_not():
    ids, ch = inputs(VARIANTS["empress"], 96)
    with pytest.raises(ValueError):
        lively(VARIANTS["predecessor"])(ids, ch)
    with torch.no_grad():
        out = lively(VARIANTS["empress"])(ids, ch)
    assert out.shape == (2, 96, 300) and torch.isfinite(out).all()


def test_predecessor_block_matches_an_independent_formulation():
    """The predecessor variant against PyTorch's own layer norm, GELU and attention, on the same weights."""
    cfg = VARIANTS["predecessor"]
    model = lively(cfg)
    ids, _ = inputs(cfg, 30)
    d, h = cfg.d_model, cfg.n_head
    with torch.no_grad():
        x = F.embedding(ids, model.p("embed.token")) + model.p("embed.position")[:30]
        for i in range(cfg.n_layer):
            n = F.layer_norm(x, (d,), model.p(f"blocks.{i}.attn.norm"), None, 1e-5)
            q, k, v = F.linear(n, model.p(f"blocks.{i}.attn.qkv")).reshape(2, 30, 3, h, d // h).permute(2, 0, 3, 1, 4).unbind()
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + F.linear(a.transpose(1, 2).reshape(2, 30, d), model.p(f"blocks.{i}.attn.out"))
            m = F.layer_norm(x, (d,), model.p(f"blocks.{i}.mlp.norm"), None, 1e-5)
            x = x + F.linear(F.gelu(F.linear(m, model.p(f"blocks.{i}.mlp.up")), approximate="tanh"), model.p(f"blocks.{i}.mlp.down"))
        want = F.linear(F.layer_norm(x, (d,), model.p("final.norm"), None, 1e-5), model.p("embed.token"))
        got = model(ids)
    assert (want - got).abs().max() < 2e-4


@pytest.mark.parametrize("name", VARIANTS)
def test_reference_agrees_with_the_written_specification(name):
    """The PyTorch implementation against the plain 64-bit implementation of docs/ARCHITECTURE.md."""
    cfg = VARIANTS[name]
    model = lively(cfg, seed=3)
    ids, ch = inputs(cfg, 14, seed=5)
    with torch.no_grad():
        got = model(ids, ch).numpy()
    for row in range(2):
        want = golden.forward(cfg.to_metadata(), model.tensors(), ids[row].tolist(), ch[row].tolist())
        assert np.abs(want - got[row]).max() < 5e-4


def test_golden_implementation_notices_a_planted_fault():
    cfg = VARIANTS["empress"]
    model = lively(cfg, seed=3)
    ids, ch = inputs(cfg, 14, seed=5)
    tensors = model.tensors()
    tensors["blocks.1.attn.scale"] = tensors["blocks.1.attn.scale"] * 1.05          # a 5% change in one small tensor
    with torch.no_grad():
        got = model(ids, ch).numpy()[0]
    want = golden.forward(cfg.to_metadata(), tensors, ids[0].tolist(), ch[0].tolist())
    assert np.abs(want - got).max() > 5e-4


@pytest.mark.parametrize("size", ["nano", "micro", "mini"])
def test_declared_sizes_run_and_learn_one_batch(size):
    cfg = SIZES[size]
    torch.manual_seed(0)
    model = Empress(cfg, seed=1)
    assert sum(p.numel() for p in model.parameters()) == cfg.n_params()
    gen = torch.Generator().manual_seed(2)
    ids = torch.randint(0, 256, (2, 25), generator=gen)
    ch = torch.full_like(ids, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(12):
        loss = model.loss(ids, ch)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
    assert loss.item() < first - 0.5, "twelve steps on one batch must reduce its loss"


def test_checkpoint_round_trip_and_tampering(small_tokenizer):
    cfg = empress_network(vocab_size=small_tokenizer.vocab_size, context=48)
    model = lively(cfg)
    blob = checkpoint.pack(cfg, model.tensors(), small_tokenizer, {"note.about": "a test"})
    cfg2, tensors, tokenizer, notes = checkpoint.unpack(blob)
    assert cfg2 == cfg and tokenizer.merges == small_tokenizer.merges and notes == {"note.about": "a test"}
    again = Empress(cfg2)
    again.load_tensors(tensors)
    ids, ch = inputs(cfg, 20)
    with torch.no_grad():
        assert torch.equal(model(ids, ch), again.eval()(ids, ch))

    def repack(change):
        t, meta = weights.loads(blob)
        change(t, meta)
        return weights.dumps(t, meta)

    def drop(name):
        return lambda t, m: t.pop(name)

    tamper = {
        "a tensor is missing": drop("blocks.2.mlp.gate"),
        "an extra tensor": lambda t, m: t.__setitem__("blocks.9.extra", np.zeros(4, np.float32)),
        "a tensor has the wrong shape": lambda t, m: t.__setitem__("final.norm", np.ones(cfg.d_model + 1, np.float32)),
        "no tokenizer": drop("tokenizer.merges"),
        "too few merges": lambda t, m: t.__setitem__("tokenizer.merges", t["tokenizer.merges"][:-1]),
        "a merge names a control token": lambda t, m: t["tokenizer.merges"].__setitem__((0, 0), 258),
        "a merge names a later token": lambda t, m: t["tokenizer.merges"].__setitem__((0, 0), 5000),
        "wrong format": lambda t, m: m.__setitem__("format", "empress-checkpoint/2"),
        "no format": lambda t, m: m.pop("format"),
        "a field is missing": lambda t, m: m.pop("n_head"),
        "an unknown field": lambda t, m: m.__setitem__("dropout", "0"),
        "leading zero": lambda t, m: m.__setitem__("n_layer", "04"),
        "too many digits": lambda t, m: m.__setitem__("context", "00000048"),
        "negative": lambda t, m: m.__setitem__("n_layer", "-4"),
        "head count does not divide width": lambda t, m: m.__setitem__("n_head", "3"),
        "huge width": lambda t, m: m.__setitem__("d_model", "9999999"),
        "unknown choice": lambda t, m: m.__setitem__("pos", "alibi"),
        "channels neither 0 nor 8": lambda t, m: m.__setitem__("channels", "4"),
        "flag not 0 or 1": lambda t, m: m.__setitem__("qk_norm", "2"),
        "vocabulary disagrees": lambda t, m: m.__setitem__("vocab_size", str(cfg.vocab_size + 1)),
    }
    for why, change in tamper.items():
        with pytest.raises(weights.WeightFileError):
            checkpoint.unpack(repack(change))
            pytest.fail(f"accepted a checkpoint where {why}")
