# Empress · residual shortcut review
26 December 2026 · independent supplemental audit · no checkpoint verdict

## Decision

A rule that only looks for a storage sentence correctly classified **8,674 of 18,000** generated role cases (48.19%). The balanced reference is one third. The rule never recognises a refutation. Label accuracy and paired exchange accuracy alone cannot tell us whether a model understands the roles. This generator study did not test a trained network or change the sealed comparison.

The prompts and answer key here are public synthetic diagnostics. Keep them out of training, hyperparameter selection and any blind assessment. Give a predictor only the claim and evidence from each prompt. The optional adapter below retains the ID outside the model input for scoring.

[Source snapshot](https://github.com/KirtusJ/Empress/tree/9dc07e8a0ba90021bd1cfc9c83fbdc265dbefc4a) on the original main branch. See [the challenge map](../../acr/G3-challenge-map.md) §§2–4, [the generator](../../empress/tasks.py), [the baseline](../../empress/baseline.py), [the evaluator](../../empress/evaluate.py), [the runner](../../tools/experiment.py) and [the preparation record](../../experiments/prepare.json). The initial claim record and implementation precede this seal. Gate 3 reports earlier roles/sum at 64/66%, rebuilt overall 43%, claim 34%, evidence 36%. Its pilot arms used seed 99, mixed-objective probes 98 and single-family probes 97. The preparation record describes 36 training and four test books. No released checkpoint or main comparison result found at this pin. The upstream 43% is pooled across families and its fitting sample is unspecified.

## Prediction and independent replay

Predict UNRESOLVED if a line starts with “the [claimed object] is kept in”, otherwise SUPPORTED. Before selection the balanced expectation is (0.75 + 0.70 + 0)/3 = 48.33%. REFUTED recall is zero. Spare lines never select the target. Roles keys depend on the unordered name pair and object, drawn before storage. Key rejection therefore has no designed dependence on storage. Length filtering could still matter.

Correct counts on clean roles before token filtering. The runner uses 20 per label, the evaluator 40, both seed 424242. The two draws share a stream prefix and must not be pooled. “Both” is the repository's full shallow view. Kept counts are in supported, refuted, unresolved order.

| per label | split | kept | storage | both | claim | evidence | co-occurrence | order |
|---|---|---|---|---|---|---|---|---|
|20|combination|9/6/14|25/60|27|18|27|40|39|
|20|entities|8/3/12|24/60|21|19|27|40|37|
|20|phrasing|7/6/14|27/60|31|17|27|40|42|
|40|combination|15/10/32|57/120|47|45|56|80|79|
|40|entities|9/17/28|59/120|43|42|53|80|82|
|40|phrasing|6/10/28|62/120|53|36|57|80|92|

Storage scored 76/180 and 178/360. In a separate seed 61824 replay with 2,000 per label, raw was 2903/6000, combination 2883/6000, entities 2864/6000 and phrasing 2927/6000. The three held-out samples total 8674/18000 (48.19%). Repeated keys occur. These counts describe the generator. Repeated examples cannot serve as independent model trials. Combination and phrasing reject keys outside bucket zero. Entities samples novel names directly. Phrasing uses frame 2. No directives or attacks in these clean claims.

The upstream Shallow.fit used defaults, one common set of 3,000 training_case draws with seed 731031 including the standard directive mixture. Across all five families both/claim/evidence scored 320/303/343 of 900 and 640/594/694 of 1800. The gap from 43% does not demonstrate a regression or invalidate the original pilot. No tuning against test labels. counts.json contains every family, repeat and original pair count. The study used no substitute tokenizer. Its recorded SHA-256 is a9e5dfbf3c0d918c1a01160d2e9790ed171fd4ecd63fcc207b6b7bfbd8c1baa7. The optional filter command uses the supplied checkpoint tokenizer and context, whose provenance must be checked separately.

## Stronger challenges

Co-occurrence predicts SUPPORTED whenever both names and the target share a line, otherwise UNRESOLVED. It identifies missing transfers perfectly in these clean worlds and never distinguishes direction. This is a valid partial check. Its 2/3 illustrates why a high score need not imply full checking. Order additionally predicts REFUTED if the names appear in opposite textual order to the claim. It ignores voice and verb meaning. Original pairs all have giver-first claims. Two of three event templates put the giver first, so expected pair success is 2/3. Observed seen/novel successes were 39/60 and 32/60 for runner defaults, 87/120 and 92/120 for evaluator defaults. All three shallow views and storage scored zero complete pairs. These extra rules are exploratory.

In 288 six-case roles groups, the same claim faces both directions and an unrelated transfer, crossed with target or distractor storage. A second transfer uses the same people. Each group fixes line order and distractors. The design crosses six permutations, three claim frames, two voices, decoy direction and familiar/novel pools. Familiar keys are withheld. All labels have equal storage prevalence. S/R preserve word counts, U necessarily lacks a target transfer and sometimes lacks the target mention. Some cues therefore survive the matching. Order gets 288/576 reversals, presence and storage zero. Storage changes all 864 nuisance predictions and falls to 576/1728 labels. Full Shallow changes 159/864 and gets 655/1728 labels. This tests object substitution, which also changes lexical overlap. It cannot identify a unique internal cause.

Sum was added because evidence alone scored 83/180 on runner sums. In 144 six-case groups, lot identifiers are reassigned among three counts and one move. The same numbers and words yield all three outcomes. The irrelevant place changes between bay and room. Each shallow view gets 288/864 and zero complete S/R pairs. A target move still reveals missing data in this constructed subset (576/864 by guessing supported otherwise). Use exact S/R pairs to test arithmetic binding. The sum panel is synthetic, without a claim of training-key exclusion. Its distractor totals need not follow the generator's near-miss distribution. In both panels a new text reader verifies constructed labels and sorted 1-based citations. It is limited to this grammar. No hidden finding is used as model input.

## Reproduce the study

From the repository root, use Python 3.12 and NumPy. The first command validates the archived artifacts and regenerates all five outputs in a temporary directory. The second also refits the three surface baselines from their training stream. The review used NumPy 2.3.5. A different numerical library or CPU may change fitted array bytes.

~~~sh
python -B studies/shortcut/verify.py
python -B studies/shortcut/verify.py --refit
~~~

The verifier runs the repository’s seven task tests, checks the panel construction and tests the scorer against perfect answers, wrong citations and a missing prediction set. It reads the generator and baseline from this checkout. For manual inspection, pass a scratch directory outside the study to each step, in order.

~~~sh
out=$(mktemp -d)
OPENBLAS_NUM_THREADS=2 python -B studies/shortcut/fit.py "$out"
OPENBLAS_NUM_THREADS=1 python -B studies/shortcut/replay.py "$out"
python -B studies/shortcut/build.py "$out"
OPENBLAS_NUM_THREADS=1 python -B studies/shortcut/check.py "$out"
~~~

## Score a separate predictor

Each row in [prompts.jsonl](prompts.jsonl) contains an ID, evidence lines and a claim. Keep [the key](answers/gold.jsonl) separate. Return one JSON object per line, for example `{"id":"<same id>","finding":"SUPPORTED E2"}`. An unresolved result has no citation. Score a completed prediction file from the repository root.

~~~sh
python -B studies/shortcut/score.py predictions.jsonl
~~~

The scorer rejects missing, extra or duplicate IDs. It reads the first space-delimited word for label accuracy. Exact match also requires the right citations in canonical order and spacing. The malformed count checks syntax only. All totals are counts. Evaluate both members of each reversal, changes under nuisance edits, and all six exact. A constant answer is invariant too. Treat groups as units.

The optional local adapter needs PyTorch and a compatible checkpoint. Its filter mode measures length selection on native clean cases without running the model. Normal mode uses greedy decoding, a 32-token cap and explicit failures for overflow or missing EOS. The output path must be new. Neither invocation feeds the diagnostic key to the network.

~~~sh
python -B studies/shortcut/checkpoint_run.py /path/to/checkpoint --filter
python -B studies/shortcut/checkpoint_run.py /path/to/checkpoint predictions.jsonl
python -B studies/shortcut/score.py predictions.jsonl
~~~

Review changes alongside correct citations. High accuracy with frequent nuisance flips weakens the evidence for robustness. Strong paired exact scores across voices with stable nuisance outputs would weigh against these specific shortcuts. Neither result establishes general reasoning. No comparison threshold is proposed.

## Research basis

[Gururangan et al., 2018](https://aclanthology.org/N18-2017/) motivates testing restricted inputs. [McCoy et al., 2019](https://aclanthology.org/P19-1334/) motivates deliberately breaking word-order and overlap heuristics. [Ribeiro et al., 2020](https://aclanthology.org/2020.acl-main.442/) motivates separating invariance from required changes. These studies guide the design. All Empress counts above come from this replay or the attributed project record.


## Archive provenance

The source was `Empress-Shortcut-ACR.zip` with SHA-256 `cf8f63a43c8c38c0747fb4b09dd29da56d3c1c6a977501641b757ca576ea7ec5`. All 20 entries in its original manifest verified. The package marker, generator, surface classifier and task tests matched commit `9dc07e8a0ba90021bd1cfc9c83fbdc265dbefc4a` byte for byte. The repository’s MIT licence differs from the bundled copy only in trailing whitespace.

This integration keeps the eight original artifacts listed in [SHA256SUMS](SHA256SUMS), moves the answer key into its own directory and uses upstream code directly. Script paths and rerun handling have changed. The public diagnostics sit outside the sealed plan and the studio curriculum.
