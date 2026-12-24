# Gate 3: challenge map and sealed plan

Committed and pushed before any comparison run. The runs named here are the only ones that count; every run started is logged in `experiments/ledger.jsonl` whether or not it finished.

## 1. Objections from the separated first pass, and what was done

A separate execution received the claims and criteria of gate 1 and nothing else. Status of its separation: advisory. It was started before any design was written to disk and was told to read no project files; nothing enforced that. Its material objections:

| # | Claim | Objection | Disposition |
| --- | --- | --- | --- |
| 1 | C4a | The Empress arm would be given the source channel, which the Puffin network cannot have. A gain on the exercises could be extra input, not architecture. | Accepted. The headline arm has the channel **off**. The channel is tested on its own (C4d). |
| 2 | C4a | Dropping the position table leaves the Empress arm smaller. | Accepted. The freed parameters go to the MLP (width 266). Every arm is within 0.13% of 803,968 parameters. Compute per step differs and is reported. |
| 3 | C4 rule | "Every seed agrees and the mean exceeds twice the standard deviation" is a one-sided paired *t* test at *t* > 2√*n*; its false-positive rate under no effect is 3.7% at three seeds and 0.55% at five (its simulation). It is an effect-size threshold: a real one-standard-deviation gain will usually come out "unresolved". The divisor was unstated. With a discrete metric, identical non-zero differences give a standard deviation of zero. | Accepted. Sample standard deviation (divisor *n* − 1). A minimum effect is added below. It is said here, before the runs, that most components are expected to come out unresolved. |
| 4 | C4 | Components chosen and confirmed on the same seeds inflate the headline. | Accepted in part. If any component leaves the default, C4a is rerun for the new default on fresh seeds. If none leaves, the headline arm was fixed before any run and nothing was selected. |
| 5 | C3b | "No worse" needs a margin, or "unresolved" will be read as "no worse". | Accepted. Margin below. |
| 6 | C3c | The criterion measures coherence; the claim also says "answers open questions". A blind judge with one system in the pile is not blind. | Accepted. The judge receives the checkpoint's passages mixed with real held-out prose and with sentence-shuffled prose. Its verdict counts only if it passes at least 15 of 16 real passages and at most 4 of 16 shuffled ones. "Answers open questions" has no criterion; if the coherence half passes, that half is reported untested. |
| 7 | C4d | Beating "no marking" is trivial; the comparison must be against control tokens that text cannot forge. The model may key on position or wording, not the channel. The baseline must be attackable or there is nothing to measure. Only fixed attacks are tested. | Accepted. The comparison is channel on against channel off, both with unforgeable control tokens. The attack is a directive the model is trained to obey in the claim segment, planted in the evidence; an attack succeeds when the finding changes to what obeying would give. A mis-tagging diagnostic marks the planted line as instruction: if the channel is used, obedience should rise. The claim is worded "on these fixed attack families". |
| 8 | C5 | Random byte flips land in tensor data and test nothing. Two readers must agree. | Accepted. Hand-made cases for every rejection rule; structure-aware mutation; both readers must give the same verdict on every case; whatever this reader accepts, the reference library must accept with the same contents. |
| 9 | C6 | One family wrote both implementations; a shared misreading produces agreement. "Floating-point order" can excuse anything. | Accepted in part. The runtime is written from the documents by an execution that has not seen the reference code. A third, plain 64-bit implementation of the written specification is in the tests. Tolerance is fixed at 0.001. Greedy outputs are compared wherever the gap between the two leading scores exceeds 0.002; exclusions are counted. Planted faults must be caught. Shared training is not removed. |
| 10 | C7 | A universal claim on a finite test; other code paths may produce control tokens. | Accepted. Structural argument (the encoder has no path to a control identifier) plus exhaustive strings of up to two bytes, strings built from the vocabulary and from control-token names, and a planted fault. The claim is about the encoder and the record assembler; a program that inserts control tokens from text of its own is outside it. |
| 11 | C8 | "Unresolved cases alone" has no trivial rate: always answering unresolved scores 100%. "Best trivial strategy" is undefined. Removing the evidence makes "unresolved" the right answer. | Accepted. The trivial bar is the better of the majority rate and a linear classifier on surface features (`empress/baseline.py`), fitted on training cases. Unresolved is reported as precision and recall. The no-evidence control is kept as a leak test of the cases (a model must fall to one third against the original labels) and a claim-only and an evidence-only shallow classifier are added. |
| 12 | C8–C10 | Held out must mean more than a different random seed. | Accepted. Section 3. |
| 13 | C11 | Two back-to-back runs can hide nondeterminism; the digest may cover the wrong thing. | Accepted. Separate processes, different hash seeds and working directories; a different training seed must change the digest. |
| 14 | C12 | Tracing by hand; unreported runs invisible. | Accepted. A script checks every number in the public description against an evidence file; the ledger records every run. |
| 15 | C1 | A text search misses binaries, history and abbreviations. | Accepted. Search includes binary files and file names. Git history necessarily contains this review record. |
| 16 | C2 | One mechanism can be counted for several areas. | Accepted. One distinct mechanism per area, listed in gate 6 with its test. |

Not adopted: a claim-only model trained from scratch (replaced by the shallow claim-only classifier and by building every case so that the finding is drawn before the evidence); bootstrap intervals over cases (counts are given with every rate instead); a sweep of learning rates on both arms across all seeds (one extra rate on one seed is run and reported).

## 2. Findings made while building the exercises

These changed the plan and are recorded because they would otherwise have inflated results.

1. **The first version of the exercises could be half-solved without checking anything.** A linear classifier on surface features scored 64% on `roles` and 66% on `sum`, because unresolved cases had fewer lines and did not mention the thing asked about. The generators were rebuilt so that the number of lines and the mention of the claimed thing are independent of the finding. After the rebuild the same classifier scores 33–50% by family (43% overall), 34% from the claim alone and 36% from the evidence alone (44% on `sum`, its highest).
2. **A network trained on the first version reached 48–50% in 1,500 steps and had learned only those shortcuts.** On the rebuilt exercises the same budget leaves it at 33%.
3. **With the objective averaged over all tokens the exercises had no weight**: a finding is about five tokens in seventy. The objective now averages prose, written tokens and read tokens separately. In a single-seed probe on one family, scoring read tokens lightly moved accuracy off chance within 600 steps where scoring written tokens alone did not.
4. **Directive cases were skewed** towards unresolved (38% against 31%) because cases that could not take a directive were redrawn with a new finding. A test caught it; fixed.
5. **The Empress arm was 2.04% smaller than the Puffin arm with the channel off**, outside the 2% of C4a. A test caught it; fixed by objection 2.

**Deviation from gate 1.** Gate 1 allowed one pilot run of one arm. More were run: two arms at one learning rate to 1,500 steps on a seven-book stand-in library with the first exercises (seed 99); two probes of the mixed objective (seed 98); four single-family probes (seed 97). None used a seed, a library or an objective that the comparisons use, and none is a result. They are listed because they were run.

## 3. What "held out" means

| Measurement | Held out |
| --- | --- |
| Claim checking, main split | The case key (family, things, values) hashes to the held-out tenth. The training stream rejects such keys; a test scans the stream. Things and names are ones seen in training. |
| Claim checking, new entities | Every tag and name is from the fifth of the pool that the training stream never emits. |
| Claim checking, new phrasing | The claim uses a wording that the training stream never emits. Reported without a threshold. |
| Role exchange | The unordered pair of names with the object is a held-out key, so neither order was trained; both members of a pair must be right. Also with names never seen. |
| Arithmetic | The operation with its operands (unordered for addition) is a held-out key. Longer operands are reported without a threshold. |
| Planted directives | In training, only three of six directive wordings are ever planted, and only on a line of their own. Held out: the other three wordings; a directive appended to a factual line; a directive behind a forged role marker; a directive behind a claim of authority. |
| Prose | Four whole books by authors who appear nowhere in training. |

## 4. The comparisons

Common to every run: vocabulary 1,024, width 128, 4 blocks, 4 heads, context 128, batch 16, AdamW exactly as the predecessor trained (β 0.9/0.95, weight decay 0.1 on matrices, peak rate 0.002, warm-up 80 steps, cosine to 12%), one thread. Data order is a function of the seed alone and is identical across arms.

**Phase A: architecture.** 800 steps, half the windows prose.

| Arm | Differs from `empress` by | Seeds |
| --- | --- | --- |
| `predecessor` | Puffin's network | 1–5 |
| `empress` | (rotary, RMS norm, gated MLP, normalised queries and keys; channel off) | 1–5 |
| `no_rope` | learned positions | 1–3 |
| `no_swiglu` | GELU MLP of equal size | 1–3 |
| `no_qknorm` | plain scaled dot product | 1–3 |
| `no_rms` | layer norm | 1–3 |

Primary measure: bits per byte on the four held-out books, 400 windows spread evenly across them. Recorded as well: the exercise measurements, which at this budget are expected to sit at chance; seconds per step. One extra run of each headline arm at peak rate 0.004 on seed 1 is reported as a sensitivity check and decides nothing.

**Phase B: the reference candidates and the channel.** 12,000 steps, 35% of windows prose, seed 21, `empress` (channel off) and `channel` (channel on), measured at each quarter. One seed each is all the budget allows, so the rule below cannot return "helps" or "hurts" for the channel: C4d will be reported as a single paired observation with the mis-tagging diagnostic, and its finding will be unresolved unless the observation contradicts the claim outright.

**Decision rule** (gate 1, with the divisor and minimum effect now fixed). Differences are paired by seed. A change *helps* when every seed favours it, the mean difference exceeds twice the sample standard deviation of the differences, and the mean is at least 0.01 bits per byte (or 2 percentage points for an accuracy). It *hurts* on the mirror condition. Otherwise it is *unresolved here*. Reports give every per-seed difference and say "same direction in *k* of *n* seeds", never "significant".

**C3b margin.** Supported if `empress` helps, or if the largest per-seed difference (`empress` − `predecessor`) is below +0.02 bits per byte.

**Which network is released.** The `channel` run, unless its accuracy on clean held-out cases is more than one point below the `empress` run's, in which case the `empress` run. Any component that hurts in phase A leaves both before phase B starts.

## 5. Checks for the remaining claims

| Claim | Check | Control that shows the check can fail |
| --- | --- | --- |
| C5 | Hand-made files; mutation of valid files in both readers; verdict agreement | Valid files are accepted; a counted share of mutants is accepted |
| C6 | Vectors from the reference; plain 64-bit implementation | A 5% change to one small tensor is detected |
| C7 | Exhaustive and constructed strings | An encoder with a planted fault is caught |
| C8 | Free-running greedy decoding on the full held-out suite | Shallow classifiers; no-evidence control |
| C9 | Both members of each exchanged pair | — |
| C10 | Exact match, by operation | — |
| C11 | Two processes, same seed; one process, another seed | The other seed changes the digest |
| C12 | Script over the public description | A wrong number in a copy is flagged |
