"""Network configuration and the named sizes."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

from . import tokenizer as tok

N_CHANNELS = 8
CH_CONTROL, CH_INSTRUCTION, CH_EVIDENCE, CH_OUTPUT, CH_TEXT = range(5)
CHANNEL_NAMES = ("control", "instruction", "evidence", "output", "text", "reserved5", "reserved6", "reserved7")
NORM_EPS = 1e-5


@dataclass(frozen=True)
class Config:
    vocab_size: int = 1024
    d_model: int = 128
    n_layer: int = 4
    n_head: int = 4
    d_ff: int = 266
    context: int = 128
    pos: str = "rope"          # "rope" | "learned"
    norm: str = "rms"          # "rms" | "layer"
    mlp: str = "swiglu"        # "swiglu" | "gelu"
    qk_norm: bool = True
    channels: int = N_CHANNELS  # 0 switches the provenance channel off
    rope_base: int = 10000

    def __post_init__(self) -> None:
        def need(ok: bool, what: str) -> None:
            if not ok:
                raise ValueError(f"invalid configuration: {what}")
        for f in fields(self):
            value = getattr(self, f.name)
            if f.type == "int":
                need(isinstance(value, int) and not isinstance(value, bool), f"{f.name} must be an integer")
            elif f.type == "bool":
                need(isinstance(value, bool), f"{f.name} must be a boolean")
        need(tok.FIRST_MERGE <= self.vocab_size <= tok.MAX_VOCAB, "vocab_size")
        need(8 <= self.d_model <= 4096, "d_model")
        need(1 <= self.n_layer <= 64, "n_layer")
        need(1 <= self.n_head <= 64 and self.d_model % self.n_head == 0, "n_head must divide d_model")
        need((self.d_model // self.n_head) % 2 == 0, "head width must be even")
        need(8 <= self.d_ff <= 16384, "d_ff")
        need(2 <= self.context <= 8192, "context")
        need(self.pos in ("rope", "learned"), "pos")
        need(self.norm in ("rms", "layer"), "norm")
        need(self.mlp in ("swiglu", "gelu"), "mlp")
        need(self.channels in (0, N_CHANNELS), "channels")
        need(2 <= self.rope_base <= 1_000_000, "rope_base")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_head

    def shapes(self) -> dict[str, tuple[int, ...]]:
        """Every weight tensor this configuration requires, by name."""
        d, f = self.d_model, self.d_ff
        out: dict[str, tuple[int, ...]] = {"embed.token": (self.vocab_size, d)}
        if self.channels:
            out["embed.channel"] = (self.channels, d)
        if self.pos == "learned":
            out["embed.position"] = (self.context, d)
        for i in range(self.n_layer):
            p = f"blocks.{i}."
            out[p + "attn.norm"] = (d,)
            out[p + "attn.qkv"] = (3 * d, d)
            out[p + "attn.out"] = (d, d)
            if self.qk_norm:
                out[p + "attn.scale"] = (self.n_head,)
            out[p + "mlp.norm"] = (d,)
            if self.mlp == "swiglu":
                out[p + "mlp.gate"] = (f, d)
            out[p + "mlp.up"] = (f, d)
            out[p + "mlp.down"] = (d, f)
        out["final.norm"] = (d,)
        return out

    def n_params(self) -> int:
        total = 0
        for shape in self.shapes().values():
            n = 1
            for s in shape:
                n *= s
            total += n
        return total

    def to_metadata(self) -> dict[str, str]:
        out = {}
        for key, value in asdict(self).items():
            out[key] = str(int(value)) if isinstance(value, bool) else str(value)
        return out

    @classmethod
    def from_metadata(cls, meta: dict[str, str]) -> "Config":
        kwargs = {}
        for f in fields(cls):
            if f.name not in meta:
                raise ValueError(f"missing configuration field {f.name}")
            text = meta[f.name]
            if f.type == "str":
                kwargs[f.name] = text
                continue
            if not (text.isascii() and text.isdigit() and len(text) <= 7 and (text == "0" or text[0] != "0")):
                raise ValueError(f"configuration field {f.name} is not a plain non-negative integer")
            value = int(text)
            if f.type == "bool":
                if value not in (0, 1):
                    raise ValueError(f"configuration field {f.name} must be 0 or 1")
                kwargs[f.name] = bool(value)
            else:
                kwargs[f.name] = value
        return cls(**kwargs)


# The predecessor's network (docs/LINEAGE.md gives its source), expressed in this
# code so that it can be trained under identical conditions. At vocabulary 1,280
# and context 256 it has exactly the predecessor's 853,120 parameters.
def predecessor_network(vocab_size: int = 1024, context: int = 128) -> Config:
    return Config(vocab_size=vocab_size, d_model=128, n_layer=4, n_head=4, d_ff=384, context=context,
                  pos="learned", norm="layer", mlp="gelu", qk_norm=False, channels=0)


# The Empress block at the same width and depth. Rotary positions need no position table, and
# the parameters that frees are given to the MLP (d_ff 266), so the two networks are the same size.
def empress_network(vocab_size: int = 1024, context: int = 128, **changes) -> Config:
    return replace(Config(vocab_size=vocab_size, d_model=128, n_layer=4, n_head=4, d_ff=266, context=context), **changes)


# Declared sizes. Only "nano" has been trained; the others are configurations,
# not models, and nothing is claimed about how they would perform.
SIZES: dict[str, Config] = {
    "nano": Config(vocab_size=1024, d_model=128, n_layer=4, n_head=4, d_ff=266, context=128),
    "micro": Config(vocab_size=4096, d_model=256, n_layer=6, n_head=4, d_ff=512, context=512),
    "mini": Config(vocab_size=8192, d_model=384, n_layer=8, n_head=6, d_ff=768, context=1024),
    "small": Config(vocab_size=16384, d_model=768, n_layer=12, n_head=12, d_ff=1536, context=2048),
    "base": Config(vocab_size=32768, d_model=1024, n_layer=24, n_head=16, d_ff=2048, context=4096),
}
