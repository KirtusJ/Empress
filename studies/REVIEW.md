# Empress publication review

26 December 2026 · Adversarial Claim Review (ACR) · Focused · G1 → G5 → G6
Commissioned by Kirtus Justus, creator of ACR. Integration and review by ChatGPT.

**Decision.** Publish both studies and retain the three experimental checkpoints. Only the first checkpoint generated the studio invitation. The last checkpoint did better at a coded task and substantially worse on the earlier text task. The evidence does not warrant replacing any part of Empress’s sealed comparison.

## G1 · Scope and criteria

The commission covers the Empress work from *The Lantern Keeper* and the earlier residual shortcut study. The publication question is whether both can be replayed from the repository and distributed on `empress/lantern` and `main` without changing the sealed experiment. The starting point is [9dc07e8](https://github.com/KirtusJ/Empress/tree/9dc07e8a0ba90021bd1cfc9c83fbdc265dbefc4a). The [challenge map](../acr/G3-challenge-map.md) controls the original comparison.

The publication requires intact weights, inputs, outputs, adverse results and runnable checks. Changes are limited to this directory and the top-level README. The separate mascot work on `claude-2/family`, studio environment, artwork and private session records are outside the commission. A minimal [guest prompt](lantern/evidence/01.request.json) connects the sampled suggestions to their use.

The integration, challenge checks and CPU rebuild were assigned separately. Reviewers shared a workspace and had access to the archived results. The rebuild tests reproducibility on one system. It supplies no blinded estimate of model quality.

## G5 · Checks and findings

| Question | Evidence and challenge | Finding |
| --- | --- | --- |
| Can the Lantern artifacts be reconstructed? | A fresh directory began with four scripts and no weights. All three checkpoints and ten JSON outputs matched byte for byte. The three training logs differed only in elapsed seconds. See the [rebuild record](lantern/evidence/retrain-chain.json). | SUPPORTED_IN_SCOPE |
| Did Empress contribute the ideas used in the first brief? | A separate [sampler](lantern/source/invitecheck.py) generated all 20 recorded token IDs from the apprentice weights before reading the answers. All three phrases occur in the brief and in the teaching menus. This establishes sampled contributions. Novel invention and the absence of seed selection remain unverified. | SUPPORTED_IN_SCOPE for contribution |
| Did the final training preserve the reader’s text performance? | On [identical prompts](lantern/evidence/retention.txt), correct distinct responses fell from 73 to 41 of 149. Responses to the ten rehearsed questions fell from ten correct to zero. Both decoded text and exact token scoring agree. | REFUTED_IN_SCOPE |
| Does the coded score beat a rule that ignores the claimed value? | The final network got 82/140. A [post hoc rule](lantern/field_controls.py) answers unresolved if the field is absent and otherwise always refutes, citing that field’s line. It got 84/140. On the complete 810-case grid the same comparison was 412 versus 630. | REFUTED_IN_SCOPE on these cases |
| Can the earlier audit be regenerated? | All eight [archived outputs](shortcut/SHA256SUMS) matched, including three freshly refitted surface classifiers. The public panel has 1,728 role and 864 sum prompts with a separate key. A storage-only rule got 8,674/18,000 generated roles right without ever predicting refutation. See [design and limitations](shortcut/). | SUPPORTED_IN_SCOPE for the generator diagnostic |
| Does either study establish general evidence checking? | The studies do not test a blind, fresh distribution. A successful rule reveals an available shortcut. It cannot establish which rule the network learned. | UNRESOLVED |

**Why keep every stage?** The reader improved from 100 to 116 exact answers on 234 rows, yet fell from 75 to 73 on 149 distinct prompts. It never cited line one on those rows. The text set had been seen during diagnosis. Removing identical training prompts, even after reversing the two lines, does not remove shared facts. The [coded study](lantern/fieldstudy.md) improved from 28 to 82, but only 13 of 35 groups passed both evidence orders in both contexts. The 140 cases already belong to the 810-case grid. Summing them would double count evidence.

**What would stop publication?** A changed checkpoint, incomplete grid, duplicate grid entry, false target, reversed training overlap or substituted or duplicated prediction identifier must be caught. The [publication tests](test_publication.py) exercise these failures and recount the saved results. The original 193 tests and eight publication tests passed locally. The CPU replay also reproduced the invitation, coded grid and retention counts. Environment details and commands are in the [Lantern](lantern/) and [shortcut](shortcut/) guides.

## G6 · Release boundary

**SUPPORTED_IN_SCOPE for publishing the supplemental work.** Both studies can be reproduced on the reviewed CPU setup. The candidate preserves the model, generator, experiment runner, tests, preparation record and original review files at the base revision. It creates no experiment ledger entries. It adds documentation, replay tools, diagnostics, experimental weights and evidence under separate paths. The [sealed plan](../acr/G3-challenge-map.md) remains the authority for any future reference checkpoint. Keep the public diagnostic prompts and keys out of blind evaluations.

Publication is complete only when both remote branches resolve to the same reviewed commit, its sole parent is the pinned base, the retrieved tree matches the tested tree, and the mascot branch is unchanged. Verify those conditions against GitHub after the updates. This in-tree review records the decision before publication. The delivery receipt records the remote result.

To repeat the local checks from the repository root with the versions in the study guides, run

```sh
python -B -m pytest -q tests studies
python -B studies/lantern/verify.py --replay
python -B studies/lantern/verify.py --train
python -B studies/shortcut/verify.py --refit
```

The reproduction scripts work in temporary directories. Exact numerical agreement across environments remains untested. This review makes no release certification or claim of independent model validation.
