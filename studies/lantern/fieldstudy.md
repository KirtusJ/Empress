# A first exercise in citing the right line

Empress's invitation proposed a red stag in a mountain pass with fireflies. Can she track which line says so? This short lesson starts from `reader.empress`, after the invitation was recorded. The original suggestion and earlier weights remain untouched.

## What she saw

Each evidence line and claim has a two-character code. For example, F3 means red stag, G5 means mountain pass and I4 means fireflies. The model sees the codes within Empress's numbered evidence and claim channels. A script supplies the codebook and grades the model's actual greedy output, including the line number and end token.

The question is whether the two supplied lines support, contradict or leave a particular field unresolved. A line with a different value for the same field contradicts the claim in this exercise. An absent field stays unresolved even if another source could tell us the answer.

The 35 groups each have four versions. Two use the original evidence in opposite orders. Two use a hypothetical rewrite in opposite orders while keeping the claim fixed. The original evidence comes from the artist, medium and year fields of the Met and MFA records in `lessons.json` and the three replies in `invitation.json`. The hypothetical rewrites are deliberately invented. The source URLs and artwork facts come from the earlier external review. Empress did not browse museum websites or inspect the painting.

## Findings

| Exact output | Before | After |
| --- | ---: | ---: |
| Museum records and contrasts | 16 / 80 | 50 / 80 |
| Invitation and contrasts | 12 / 60 | 32 / 60 |
| Total | 28 / 140 | 82 / 140 |
| Both line orders correct | 0 / 70 | 32 / 70 |
| Both orders in both contexts correct | 0 / 35 | 13 / 35 |

With F3 and I4 she tracked the stag through both swaps and substitutions. With F3 and G5 she cited line one for the stag and repeated that citation after the stag moved to line two. These cases are entries 100–103 and 80–81 respectively in the zero-based records array in `fieldstudy-after.json`. She remains unreliable as a reviewer.

As a countercheck, `fieldgrid.py` tried each of five reserved field pairs in both orders, every three-by-three combination of their values, and all nine claims within their domain. She got 412 of 810 right. This count **includes** the 140 project prompts. The remaining cases scored 330 of 670. When the wrong line contained the claim's digit in a refutation case, only 32 of 120 were exact. All grid tuples are synthetic checks, including combinations with no historical basis.

## Scope and replay

The codebook narrows the task considerably. The underlying facts and symbols are familiar. The new training stream used random combinations of codes and excluded both orders of all five test field pairs. The design file was written before these 1,750 updates. All five possible answer strings appeared 7,000 times each in the stream, including repeats. Both checkpoints were scored after training ended. The grouped cases are related and give descriptive counts only. These results establish neither free-text reasoning nor an independent benchmark.

From the repository root, run `python studies/lantern/verify.py --replay` for inference or `python studies/lantern/verify.py --train` to rebuild all three stages. Both work in a temporary directory. The [design](artifacts/fieldstudy-design.json), [training log](evidence/fieldstudy.log) and [source](source/fieldstudy.py) record the seed, parent digest, sampling order, training stream digest, loss samples and final checkpoint digest. The [before](artifacts/fieldstudy-before.json) and [after](artifacts/fieldstudy-after.json) ledgers retain generated IDs, expected answers and errors.

The [publication review](../REVIEW.md) adds a retention check and compares the coded results with simple rules. Those checks were devised after training.
