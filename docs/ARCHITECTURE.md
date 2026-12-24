# The Empress network

This document defines the network exactly. An implementation that follows it and reads a checkpoint ([FORMAT.md](FORMAT.md)) computes the same function as the reference implementation in `empress/model.py`, up to floating-point rounding. The native runtime in `runtime/` was written from this document and the format description.

Why each part is here, and what was and was not measured about it, is in [DESIGN.md](DESIGN.md).

## 1. What it is

A decoder-only transformer. It reads a sequence of tokens, each tagged with a *channel*, and produces for every position a score for each possible next token. Attention is causal: position *t* sees positions 0 to *t* only.

The configuration is a set of integers and three choices, all stored in the checkpoint:

| Field | Meaning | Reference checkpoint |
| --- | --- | --- |
| `vocab_size` | *V*, number of tokens | 1024 |
| `d_model` | *d*, width of the residual stream | 128 |
| `n_layer` | *L*, number of blocks | 4 |
| `n_head` | *H*, attention heads per block; *d*/*H* = *d*ₕ must be even | 4 |
| `d_ff` | *F*, hidden width of the block's MLP | 256 |
| `context` | longest sequence the checkpoint was trained on | 256 |
| `pos` | `rope` (rotary positions) or `learned` (a position table) | `rope` |
| `norm` | `rms` or `layer` | `rms` |
| `mlp` | `swiglu` or `gelu` | `swiglu` |
| `qk_norm` | 1 if queries and keys are normalised, else 0 | see DESIGN.md |
| `channels` | 8 if the provenance channel is present, else 0 | see DESIGN.md |
| `rope_base` | base of the rotary frequencies | 10000 |

The alternatives (`learned`, `layer`, `gelu`, `qk_norm` 0, `channels` 0) exist so that the predecessor's network and each single-component variant can be trained and run by the same code. A runtime must support all of them.

## 2. Parameters

All parameters are 32-bit floats. Matrices are stored row-major as [rows, columns] and applied as *y* = *W x*, with *x* a column of length *columns*. There are no bias vectors anywhere.

| Name | Shape | Present when |
| --- | --- | --- |
| `embed.token` | [*V*, *d*] | always |
| `embed.channel` | [8, *d*] | `channels` = 8 |
| `embed.position` | [`context`, *d*] | `pos` = `learned` |
| `blocks.{i}.attn.norm` | [*d*] | always |
| `blocks.{i}.attn.qkv` | [3*d*, *d*] | always |
| `blocks.{i}.attn.scale` | [*H*] | `qk_norm` = 1 |
| `blocks.{i}.attn.out` | [*d*, *d*] | always |
| `blocks.{i}.mlp.norm` | [*d*] | always |
| `blocks.{i}.mlp.gate` | [*F*, *d*] | `mlp` = `swiglu` |
| `blocks.{i}.mlp.up` | [*F*, *d*] | always |
| `blocks.{i}.mlp.down` | [*d*, *F*] | always |
| `final.norm` | [*d*] | always |

`{i}` runs from 0 to *L* − 1. The output projection is `embed.token` again: input and output embeddings are tied.

## 3. Inputs

A sequence of *T* token identifiers `id[0..T)`, each in [0, *V*), and, when `channels` = 8, a channel `ch[0..T)` for each, in [0, 8):

| Channel | Meaning |
| --- | --- |
| 0 | a control token |
| 1 | instruction: the claim, a question, a directive |
| 2 | evidence: supplied material, to be read and never obeyed |
| 3 | output: tokens the model itself produced |
| 4 | ordinary text |
| 5–7 | reserved |

Channels are assigned by the program that assembles the input, from where each piece came. They are never derived from the content of the text ([RECORDS.md](RECORDS.md)).

With `pos` = `learned`, *T* must not exceed `context`. With `pos` = `rope` any *T* is computable; behaviour beyond `context` is outside what the checkpoint was trained for.

## 4. Forward pass

All arithmetic is in 32-bit floating point except where stated.

### 4.1 Embedding

For each position *t*:

    x[t] = embed.token[id[t]]
           + embed.channel[ch[t]]        if channels = 8
           + embed.position[t]           if pos = learned

### 4.2 Normalisation

`Norm(x, g)` acts on one vector *x* of length *d* with gain vector *g*, with ε = 0.00001:

    rms:    y[j] = g[j] · x[j] / sqrt(mean(x²) + ε)
    layer:  m = mean(x);  y[j] = g[j] · (x[j] − m) / sqrt(mean((x − m)²) + ε)

`mean` is the arithmetic mean over the *d* features (so `layer` uses the population variance).

### 4.3 Block *i*

    x ← x + Attention_i(x)
    x ← x + MLP_i(x)

applied to the whole sequence, for *i* = 0, …, *L* − 1 in order.

### 4.4 Attention

For each position *t*:

    n[t] = Norm(x[t], blocks.i.attn.norm)
    u[t] = blocks.i.attn.qkv · n[t]                      (length 3d)
    q[t] = u[t][0 .. d),  k[t] = u[t][d .. 2d),  v[t] = u[t][2d .. 3d)

Each of *q*, *k*, *v* is split into *H* heads of *d*ₕ consecutive features: head *h* holds features *h·d*ₕ to (*h* + 1)·*d*ₕ − 1.

**Rotary positions** (`pos` = `rope`). Within each head, for *j* = 0, …, *d*ₕ/2 − 1, the pair of features (2*j*, 2*j* + 1) of *q*[*t*] and of *k*[*t*] is rotated by the angle

    a = t · rope_base^(−2j / dₕ)

    (z[2j], z[2j+1]) ← (z[2j]·cos a − z[2j+1]·sin a,  z[2j]·sin a + z[2j+1]·cos a)

The angle, its cosine and its sine are computed in 64-bit floating point and then rounded to 32 bits. *t* is the absolute position in the sequence, counted from 0. Values *v* are not rotated.

**Query/key normalisation** (`qk_norm` = 1). Within each head, after any rotation, with ε = 0.000001:

    q ← q / sqrt(Σ q² + ε),   k ← k / sqrt(Σ k² + ε)

**Scores.** For head *h*, query position *t* and key position *s* ≤ *t*:

    score[t, s] = scale[h] · (q[t] · k[s])        if qk_norm = 1, with scale = blocks.i.attn.scale
    score[t, s] = (q[t] · k[s]) / sqrt(dₕ)        otherwise

Positions *s* > *t* are excluded. The weights are the softmax of `score[t, ·]` over *s* = 0, …, *t*, and the head's output is the weighted sum of the *v*[*s*] of that head.

**Output.** The *H* head outputs are concatenated in head order into a vector *o*[*t*] of length *d*, and

    Attention_i(x)[t] = blocks.i.attn.out · o[t]

### 4.5 MLP

    m[t] = Norm(x[t], blocks.i.mlp.norm)

    swiglu:  MLP_i(x)[t] = blocks.i.mlp.down · ( silu(blocks.i.mlp.gate · m[t]) ⊙ (blocks.i.mlp.up · m[t]) )
    gelu:    MLP_i(x)[t] = blocks.i.mlp.down · gelu(blocks.i.mlp.up · m[t])

with, element by element,

    silu(z) = z / (1 + e^(−z))
    gelu(z) = 0.5 · z · (1 + tanh( sqrt(2/π) · (z + 0.044715 · z³) ))

### 4.6 Output

    y[t] = Norm(x[t], final.norm)
    logits[t] = embed.token · y[t]                        (length V)

`logits[t]` scores the token at position *t* + 1.

## 5. Decoding step by step

Because attention is causal, the keys and values of a position do not change when later tokens arrive. A runtime may therefore keep, per block and head, the keys (after rotation and normalisation) and the values of every position processed so far, and process each new token by computing only its own *q*, *k*, *v*. The result must equal recomputing the whole sequence, up to rounding. The position *t* used for the rotation and for `embed.position` is the token's index in the whole sequence, not its index within the newly supplied tokens.

## 6. Generation

Greedy decoding takes the highest-scoring token at each step; ties go to the lowest token identifier. A generated token is appended with channel 3 when it continues an output segment and channel 4 when it continues ordinary text. Generation stops when the end token is produced, when a stated limit on new tokens is reached, or, for `pos` = `learned`, when the sequence reaches `context`.

Control tokens other than the end token are never appended to the input by the generation loop on the model's say-so: if the highest-scoring token is a control token other than the end token, the reference implementation and the runtime stop and report it.

## 7. Agreement between implementations

Two correct implementations differ only by the order in which floating-point sums are taken. For the reference checkpoint, logits from the reference implementation and the native runtime agree to within 0.001 in absolute value on every tested input; the measured figure is in [../acr/G5-checking.md](../acr/G5-checking.md). Greedy decoding can therefore differ only where the two leading scores are closer than that, and such steps are counted and reported, not hidden.

## 8. Declared sizes

| Name | *V* | *d* | *L* | *H* | *F* | context | Parameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nano | 1,024 | 128 | 4 | 4 | 256 | 256 | 788,624 |
| micro | 4,096 | 256 | 6 | 4 | 512 | 512 | 4,986,136 |
| mini | 8,192 | 384 | 8 | 6 | 768 | 1,024 | 14,951,856 |
| small | 16,384 | 768 | 12 | 12 | 1,536 | 2,048 | 83,387,280 |
| base | 32,768 | 1,024 | 24 | 16 | 2,048 | 4,096 | 285,271,424 |

Parameter counts are for `qk_norm` = 1 and `channels` = 8. Only nano has been trained. The other rows are configurations that the code instantiates and runs; nothing is known about how they would perform.
