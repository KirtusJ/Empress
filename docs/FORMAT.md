# File formats

Two things are stored: weights and the tokenizer. Both live in one file, a *checkpoint*, whose container is a strict subset of the [safetensors](https://github.com/huggingface/safetensors) format. A checkpoint written here can be opened by the reference safetensors library. The readers here accept only what the writer here produces.

Nothing in a checkpoint is executable, and no reader evaluates, imports or unpickles anything from it.

## 1. Container

    bytes 0–7     N: unsigned 64-bit little-endian integer, the length of the header
    bytes 8–8+N   the header
    the rest      tensor data

**Header.** ASCII text. One JSON object written in exactly one way:

    {"__metadata__":{"key":"value",…},"name":{"dtype":"F32","shape":[rows,cols],"data_offsets":[begin,end]},…}

followed by enough spaces (0x20) to make *N* a multiple of 8.

- No whitespace anywhere except that trailing padding.
- `__metadata__` comes first. It is omitted when there is no metadata. Its keys are in ascending byte order and unique. Keys and values are strings of printable ASCII (0x20–0x7E) other than `"` and `\`, at most 4,096 characters; keys are not empty.
- Tensor entries follow, in the order of their data: every `F32` tensor before every `I32` tensor, and by name in ascending byte order within each type. Names are 1–64 characters from `a–z`, `0–9`, `.` and `_`, and unique.
- Within an entry the members are `dtype`, `shape`, `data_offsets`, in that order. `dtype` is `F32` or `I32`. `shape` holds one or two integers, each from 1 to 2,147,483,647. `data_offsets` holds two integers.
- Integers are written in decimal with no sign, no leading zero, no fraction and no exponent.
- No escapes, no floats, no `null`, `true` or `false`.

Because the spelling is fixed, a reader may parse the header in any way it likes and then compare the header bytes with the canonical spelling of what it parsed; any difference is a rejection. The Python reader does this. The native reader parses the fixed grammar directly. The two must agree on every file.

**Data.** Offsets are relative to the first byte after the header. The first tensor starts at 0, each next tensor starts where the previous one ends, and the last ends at the last byte of the file. For every tensor, `end − begin` = 4 × the product of its shape. Values are little-endian, row-major.

**Limits.** *N* ≤ 1,048,576. At most 4,096 tensors. File size at most 4,294,967,296 bytes. Every `F32` value is finite and at most 1,000,000 in magnitude.

**A reader must reject**, without reading past the end of the file and without allocating more than the file's own size plus a fixed amount: a file shorter than 8 bytes; *N* larger than the limit or larger than the file; a header that does not begin with `{`; any byte outside ASCII; anything that is not the canonical spelling above, including duplicate keys, reordered members, unknown members, alternative number forms and other padding; an unknown `dtype`; a shape with no dimension, more than two, or a dimension below 1; a shape whose byte size differs from its offsets; a shape product that overflows; a first offset other than 0; a gap or an overlap between tensors; data that ends before or after the end of the file; a non-finite or oversized value.

## 2. Checkpoint

A checkpoint is a container whose metadata has the key `format` with the value `empress-checkpoint/1` and one key for each configuration field of [ARCHITECTURE.md](ARCHITECTURE.md):

| Key | Value |
| --- | --- |
| `vocab_size`, `d_model`, `n_layer`, `n_head`, `d_ff`, `context`, `rope_base` | a decimal integer of at most 7 digits with no leading zero |
| `qk_norm` | `0` or `1` |
| `channels` | `0` or `8` |
| `pos` | `rope` or `learned` |
| `norm` | `rms` or `layer` |
| `mlp` | `swiglu` or `gelu` |

Any other metadata key must begin with `note.` and is free text for people. A reader ignores notes and must not act on them.

Bounds: 272 ≤ `vocab_size` ≤ 65,536; 8 ≤ `d_model` ≤ 4,096; 1 ≤ `n_layer` ≤ 64; 1 ≤ `n_head` ≤ 64, dividing `d_model`, with `d_model`/`n_head` even; 8 ≤ `d_ff` ≤ 16,384; 2 ≤ `context` ≤ 8,192; 2 ≤ `rope_base` ≤ 1,000,000.

The tensors are exactly those the configuration requires ([ARCHITECTURE.md](ARCHITECTURE.md), section 2), each `F32` with exactly the required shape, plus the tokenizer tensor `tokenizer.merges`. A missing tensor, an extra tensor or a wrong shape is a rejection. Sizes are taken from the configuration only after they have been checked against the tensors actually present.

## 3. Tokenizer

**Vocabulary.**

| Identifiers | Meaning |
| --- | --- |
| 0–255 | the byte with that value |
| 256–271 | control tokens; they stand for no bytes |
| 272 and up | merges |

Control tokens: 256 `pad`, 257 `bos`, 258 `eos`, 259 `text`, 260 `evidence`, 261 `claim`, 262 `finding`, 263 `ask`, 264 `answer`; 265–271 are reserved.

`tokenizer.merges` is an `I32` tensor of shape [*M*, 2] with *M* = `vocab_size` − 272 ≥ 1. Row *r* defines token 272 + *r* as the bytes of its first entry followed by the bytes of its second. Both entries must be byte or merge tokens already defined (never a control token, never 272 + *r* or later), no pair may appear twice, and no merge may be longer than 25 bytes.

**Encoding** turns bytes into tokens. It never produces a control token.

1. Cut the input into *pieces*, scanning from the left. A *letter* is a byte in `A–Z`, `a–z` or 0x80–0xFF. If the current byte is a space (0x20) and the next byte is a letter, the piece is that space followed by the run of letters after it, up to 24 letters. If the current byte is a letter, the piece is the run of letters starting there, up to 24. Otherwise the piece is the current byte alone.
2. A piece of one byte is that byte's token.
3. For a longer piece, start with one token per byte. Among all adjacent pairs that are merges, find the one whose merge token has the lowest identifier; replace every occurrence of that pair, scanning left to right without overlap, with the merge token. Repeat until no adjacent pair is a merge.

**Decoding** concatenates the bytes of each token. Control tokens contribute nothing. Decoding the encoding of any byte string returns that byte string.

The input is never normalised: no case folding, no Unicode normalisation, no whitespace changes.

## 4. What a digest does and does not tell you

Releases list the SHA-256 of each file in an unsigned manifest. A matching digest shows that a file is the same as the one the manifest describes. It does not show who made either of them: someone able to replace the file can replace the manifest. Compare against a digest obtained some other way if that matters.
