# Empress — claim review, gate 1: grounding

**Review:** EMP-R1 (root; construction and assessment of Empress 0.1)
**Protocol:** Adversarial Claim Review, Core 1.0, as published at `github.com/KirtusJ/acr-protocol`, commit `532032da7f9b`. Core descriptor digests were recomputed locally and match `method/RELEASE/Core_Descriptor.json` (Specification `649211ff…f34d6`, Record Contracts `7f487b1f…294b9`, Methods Catalog `b80d9b7e…bf621`). The Command Interface attachment is not used.
**Director and decision owner:** Kirtus Justus (human; commissioned this review directly, 24 December 2026, B.C. Pacific Time, PCT, UTC−07:00).
**Work performed by:** Claude (Anthropic; model `claude-fable-5-2` as the host identifies it), with further executions of the same model as sub-assistants. No endorsement by Anthropic is implied.

This file was committed before any external source was consulted and before any Empress code existed. Later gates append; they do not edit the claims, criteria or predictions below.

## 1. Commission

The commissioning instruction, in the Director's words:

> take on the Puffin project as your own (https://github.com/KirtusJ/Puffin), transition it to the brand of Charlotte as an addition to the Emperor family. (So, to be clear, Puffin was the brand, and it is being completely rebranded, and refactored, to *Empress*. Nothing from Puffin has to remain - you can start from scratch if necessary, and only if necessary - your judgement wins out across the board here.)
>
> (Name: Empress, Mascot: Charlotte)
>
> Empress is to be acr, security, grounding, research, mathematics, science, engineering, and construction focused, while maintaining general-purpose model capability. Expansion and improvement of the transformer/neural network is a key focus in this pass.

Further direction in the same instruction: use sub-assistants; ground against standard practice, current work and the literature where useful; the repository `github.com/KirtusJ/Empress` is empty and is to be populated and pushed; `github.com/KirtusJ/acr-protocol` is a strong focus; initiative beyond the request is invited.

**Settings.** Purpose: construct and assess. Arrangement: unary, with one comparative component (the Empress network against the Puffin network). Extent intended: TOTAL for the software, formats and reference checkpoint in the release tree; PARTIAL for Empress as a language model in general, because only one small checkpoint can be trained and examined here. Procedure: FULL, gates G1–G6 in order. Governance: HUMAN_DIRECTED, with design judgement delegated to Claude by the instruction above. Recurrence: one bounded assessment.

**Reading of one word.** "Construction" is read as the building of artifacts (code, designs, proofs, records), which is also the sense ACR gives it. If the building trade was meant, the list of subject areas changes; nothing built in this pass depends on the choice.

## 2. Target and whole

**Target.** Empress: the network definition, tokenizer, weight and tokenizer file formats, training and evaluation code, native runtime, reference checkpoint and documentation that this pass places in `github.com/KirtusJ/Empress`. During construction the Target is this brief and the output it permits; at release it is the exact commit named in gate 6.

**Reference whole.** The release tree at that commit. Puffin at commit `25fdcda` is the starting point and the comparison baseline. It is not part of the Target.

**Excluded.** The Emperor, Humboldt, Canary and Splendida repositories; Puffin's desktop application, workshop programs and Emperor integrations, unless the audit of Puffin shows one is needed; any model larger than can be trained on the available machine.

## 3. Participants and overlap

| Participant | Kind | Duties in this review |
| --- | --- | --- |
| Kirtus Justus | HUMAN | Director; decision owner for acceptance and for anything published under his name |
| Claude, main execution | AUTOMATED | Coordinator, Author, Case Developer, Challenger, Checker, Assessor, Recorder, Courier |
| Claude, separate executions | AUTOMATED | Source Reviewer; Challenger on a separated first pass; Checker on separated re-runs; implementer of the native runtime from the written specification |

One model performs every automated duty. A challenge made by the main execution against its own case is a self-check made with exposure to that case. A separate execution removes that exposure where stated; it does not remove shared training, shared sources or shared error tendencies. No human reads the work before release; the Director decides afterwards what to rely on.

## 4. Resources, limits and stopping rule

One working session. Two CPU cores, about 7 GB of memory, no GPU. Network access from the build machine is limited to package registries and GitHub; web search and page fetching are available for reading sources. Training and experiment budget: about two and a half hours of machine time in total. The review stops when gate 6 is delivered or the budget is spent, whichever is first; anything unfinished is listed as unfinished.

Permitted effects: creating files in the working copy; pushing to `KirtusJ/Empress`. No other repository is written to.

## 5. Access and fidelity

| Setting | Value |
| --- | --- |
| Delivery | RETRIEVAL: the Core specification and its two used attachments were read in full from the cloned repository |
| Extent | `acr.core` 1.0 at the digests above |
| Grounding | Stated per claim at gate 5. At this gate: NONE for external facts; the predictions in section 8 are recall |
| Execution | Stated per check at gate 5 |
| Observability | BLACK_BOX for every automated participant: their outputs are evidence of what they produced, not of how |
| Reasoning trace | UNKNOWN to the participants themselves; not relied on |
| Calibration Record | NONE for any participant |

## 6. Claims from the commission

Each is stated as read, with the criterion that will decide it. Where a claim has parts, each part gets its own finding.

**C1. Rebrand.** Empress has replaced Puffin as the project's name, with Charlotte as its mascot and a place in the Emperor family. Nothing ships under the Puffin name.
*Criterion:* a case-insensitive search of the release tree for `puffin` finds it only in the lineage note, credits and this review record; no file, module, command, format or checkpoint is named for it.

**C2. Focus.** Empress is focused on ACR, security, grounding, research, mathematics, science, engineering and construction.
*Reading:* a design brief for the project, not a statement that a checkpoint trained in this pass is competent in eight fields.
*Criterion:* for each of the eight areas the release contains at least one concrete mechanism or measurement that serves it and that is exercised by a test or a recorded run; the public description claims no more than those mechanisms and measurements show. Competence is the subject of C8–C10.

**C3. General-purpose capability is maintained.**
- **C3a, interface.** Any byte string can be given as input and any byte string can be produced as output. *Criterion:* exact round trip on arbitrary bytes (C7), and no input the tokenizer or runtime rejects for its content.
- **C3b, no regression in ordinary language modelling.** Trained identically, the Empress network models held-out general English no worse than the Puffin network. *Criterion:* the comparison in C4a, read on the English portion alone.
- **C3c, general competence.** The reference checkpoint writes coherent ordinary prose and answers open questions. *Criterion to support:* on 16 fixed prompts outside the training data, unedited first draws, at least 12 are judged coherent to the end of the passage by a reader that is not the main execution and is not told which system wrote them. Fewer than 12 refutes it for this checkpoint.

**C4. The network is expanded and improved.**
- **C4a, improved.** With parameter count within 2%, and the same tokenizer, data order, step count and seeds, the Empress network reaches lower held-out loss than the Puffin network (the decoder in Puffin's `transformer/network.py` at `25fdcda`) and higher exact-match accuracy on the grounded tasks.
- **C4b, each part justified.** Every component of the default network that differs from Puffin's has a recorded leave-one-out result, or is marked as inherited from the literature and not verified here.
- **C4c, expanded.** (i) The same code instantiates each declared larger size and completes a forward and backward pass. (ii) Step-by-step decoding with a key/value cache gives the same logits as recomputing the whole sequence. (iii) Usable context is not fixed by a learned position table.
- **C4d, provenance channel.** Marking every input token with the standing of its source (instruction, supplied evidence, model output, plain text), by a channel that the text itself cannot set, lowers the rate at which instructions planted in evidence change the answer, on attack families held out of training, without lowering accuracy on clean cases by more than one percentage point.

*Decision rule for C4a, C4b and C4d,* fixed now and applied per comparison: with the per-seed differences paired by seed, a component or network **helps** when every seed favours it and the mean difference exceeds twice the standard deviation of the paired differences; it **hurts** when every seed is against it by the same margin test; otherwise the comparison is **unresolved here**. A component that hurts leaves the default network. A component that is unresolved here stays only if an inspected external source supports it or it supplies a structural property the design needs, and it is then labelled as inherited and unverified here. The number of seeds, steps and cases is sealed at gate 3 before any comparison run; one pilot run of a single arm may be used to choose them and is excluded from results.

## 7. Claims of the reviewer's construction

These are claims I am making for the thing I intend to build. A finding on any of them is a finding on a claim I constructed.

**C5. Weight loading is safe.** The weight reader executes no code from the file, accepts every valid file, and rejects every malformed file in a fuzzing corpus with an error: no crash, no panic, no hang, no allocation beyond a declared bound. *Refuted by* one counterexample.

**C6. Two implementations agree.** A native runtime written from the written specification, not from the reference code, reproduces the reference logits within a stated tolerance on random prompts up to full context, and produces the same tokens under greedy decoding. *Refuted by* one disagreement beyond tolerance that is traced to either implementation and not to floating-point order.

**C7. The tokenizer is lossless and its control tokens are unreachable.** Decoding the encoding of any byte string returns that byte string; no text input, whatever it contains, encodes to a control token. *Refuted by* one counterexample.

**C8. Grounded claim-checking.** Given short evidence and a claim, the reference checkpoint returns the correct finding (supported, refuted, or not settled by the evidence) on held-out cases at a rate at least 20 percentage points above the best trivial strategy, for each task family and for the not-settled cases taken alone. *Control that must also pass:* with the evidence removed, accuracy falls to the trivial rate; if it does not, the test leaks its answers and supports nothing.

**C9. Role binding under exchange.** For pairs of cases that differ only in which party holds which role, the reference checkpoint answers both members of the pair correctly on at least 90% of held-out pairs. Puffin's own record reports that its checkpoint did this on none of its main challenge rows; that is a statement by Puffin about a differently trained model and is not a comparison made here.

**C10. Exact arithmetic within range.** On held-out integer problems of the sizes seen in training, exact-match accuracy is at least 95%. For operands longer than any seen in training, accuracy is reported with no threshold.

**C11. Training is deterministic.** Two runs with the same seed, configuration, thread count and machine produce bit-identical weights. *Refuted by* differing digests.

**C12. The release says only what was measured.** Every number in the public description traces to an evidence file written by a command in the repository, and a separate execution working from a clean clone reproduces the checks it is able to run.

## 8. Predictions made before grounding

Recall and judgement, not evidence. They are recorded so that the result can be compared with what I expected.

| Claim | Prediction | Confidence |
| --- | --- | --- |
| C3c | Fails. A model near one million parameters trained for under an hour on two cores does not write coherent passages. | High |
| C4a | Empress network ahead by 1–4% in bits per byte on English, and clearly ahead on the grounded tasks. | Moderate |
| C4b | Rotary positions help the tasks more than the prose. A gated MLP helps slightly. Query/key normalisation is neutral or slightly positive. Root-mean-square normalisation is indistinguishable from layer normalisation at this size. | Low to moderate |
| C4d | Small or no measurable effect, because control tokens that text cannot produce already tell the network where evidence begins and ends. I put the chance of a clear benefit near 40%. | Low |
| C5–C7 | Hold, after defects found by fuzzing and differential testing are fixed. I expect to find at least one defect in my own first version. | Moderate |
| C8 | At least 90% on simple families; the not-settled cases are learnable. | Moderate |
| C9 | At least 90% when the task is trained directly. | Moderate |
| C10 | At least 95% in range; under 30% beyond it. | Moderate |
| C11 | Holds on one machine with a fixed thread count. | Moderate |

A preferred outcome is not a prediction. I would like every component to help; that preference supplies no support.
