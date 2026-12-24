# Gate 2: the case for Empress as designed

This is the strongest case I can make for the design, written by the party that made the design. It is constructive development: the starting point is Puffin, and the changes from it are listed. Nothing here is a finding.

## 1. What Empress is for

A language model that is asked one kind of question well: *given this evidence, is this claim supported, refuted, or not settled?* It answers in a fixed form, names the lines it relied on, and is built so that the evidence it reads cannot give it orders. It remains an ordinary language model: any bytes in, any bytes out, prose as well as records.

The case rests on one observation from the audit of the predecessor. Puffin modelled its stories with falling loss and still could not say who gave what to whom: on its own exchange probes it named the same object under both assignments in 293 of 300 cases. Its project recorded this carefully and drew the right conclusion, that lower loss is not tracking. Empress takes that conclusion as its brief. The thing a small model is most likely to be useful for in a review is exactly the thing Puffin could not do: hold a claim against specific lines and report what they do and do not establish.

## 2. The changes from Puffin, and the support claimed for each

| Area | Puffin | Empress | Why |
| --- | --- | --- | --- |
| Purpose | Continue stories | Check claims against evidence; arithmetic; prose | The brief |
| Positions | Learned table; copying failed at an offset of one | Rotary, relative | Puffin's own offset result; mixed external evidence, to be tested here |
| Normalisation | Layer norm, gain only | RMS norm, gain only | Cheaper, no reported harm; to be tested here |
| MLP | GELU, 3× | Gated (SwiGLU), same parameter count | Small reported gain; to be tested here |
| Attention | Dot product over √d | Normalised queries and keys with a learned scale per head | Best-replicated single change in the literature, at larger sizes; to be tested here |
| Source of each token | Not represented | A channel embedding set by the assembling program | New; to be tested here against control tokens alone |
| Tokenizer | Byte-pair, pieces by regular expression, digits merge | Byte-pair, digits and punctuation always single tokens, bounded piece length | Arithmetic and exact comparison; linear-time encoding on hostile input |
| Control tokens | Three, outside the text encoder | Sixteen reserved, outside the text encoder | Kept; structure for records |
| Weight file | Raw floats behind a four-byte tag; shape in source code | Self-describing, a strict canonical subset of safetensors, tokenizer inside | Puffin's format could not describe a model |
| Second implementation | NumPy reader sharing the model definition | Rust runtime written from the written specification by a separate execution; a third plain implementation in tests | Agreement that does not rest on shared code |
| Training text | Synthetic children's stories, whitespace collapsed | Forty public-domain books on science, logic, engineering and building, with some ordinary prose; no normalisation; generated records | Puffin left a sixth of its vocabulary untrained |
| Objective | Next token everywhere | Prose, what the model writes, and (lightly) what it reads, each averaged separately | A finding is five tokens in seventy; averaged with the rest it has no weight |
| Checks | Some compare stored results with stored results | Every check runs the thing it checks; planted faults confirm that checks can fail | Puffin's fabricated-count defect |

## 3. Why these and not others

Considered and not adopted, with the reason:

- **Weight sharing across depth** to buy width: costs loss at equal compute in the one controlled study found, and compute is what is scarce here.
- **Differential attention, the normalised transformer, value residuals, speedrun machinery:** gains shrink or vanish in independent runs or are untested below tens of millions of parameters.
- **A different optimiser:** the predecessor's own recipe is used unchanged for every arm, so that no arm is favoured by tuning. The literature suggests retuning would gain more than any architectural change; that is recorded as a limitation, not done.
- **Special number embeddings:** reported for arithmetic-only training; untested mixed with prose. Reversed answer digits and single-digit tokens are adopted instead, on stronger evidence.
- **Untied output embeddings:** about 16% more parameters at this vocabulary for an effect the literature cannot sign.

## 4. What the case assumes and where it is weakest

1. **That the exercises can be learned at this size in this budget.** Nothing external supports it; the binding literature concerns far larger models. If they are not learned, the purpose stated in section 1 is an intention and nothing more.
2. **That the source channel adds anything to control tokens that text cannot forge.** The two papers that tested the idea disagree, at ten-thousand-fold larger scale, by fine-tuning.
3. **That improvements in prose loss matter.** The predecessor showed they need not.
4. **That generated exercises say something about real claims.** They say nothing about them. The exercises are closed worlds with stated conventions.
5. **That one model family reviewing its own construction finds its own errors.** Partly, where a check executes something; not where judgement is shared.

## 5. What would count as the design having failed

- The Empress network not ahead of the Puffin network on held-out prose at equal size, data and steps.
- The reference checkpoint at chance on the exercises, or passing them only where a shallow classifier also passes.
- The two implementations disagreeing in a way traced to the specification.
- A malformed file that crashes either reader.
