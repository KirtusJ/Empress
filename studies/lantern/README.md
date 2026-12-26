# The Lantern Keeper

Empress suggested **a red stag, a mountain pass and fireflies** for a painting made in Macaw on Tailorbird OS. The [first guest request](evidence/01.request.json) used all three suggestions. Taylor’s home-model artist chose to carry the light from a moonlit lake into the stag’s antlers.

These are **experimental checkpoints for replay**. They come from a separate CPU exercise based on [9dc07e8](https://github.com/KirtusJ/Empress/tree/9dc07e8a0ba90021bd1cfc9c83fbdc265dbefc4a). None qualifies as the reference model under the [sealed comparison](../../acr/G3-challenge-map.md). The guest requested the picture after the first lesson. The other two lessons followed that choice.

## What to open

| Weights | Training from the previous stage | What the weights reproduce |
| --- | --- | --- |
| [apprentice.empress](artifacts/apprentice.empress) | 801 updates from random weights | Invitation, short evidence checks and rehearsed answers |
| [reader.empress](artifacts/reader.empress) | 1,401 updates using paired alternatives and line reversals | Remedial text exercise |
| [fieldstudy.empress](artifacts/fieldstudy.empress) | 1,750 updates on synthetic two-character codes | Citation exercise and exhaustive coded contrasts |

Each file uses Empress’s native [format](../../docs/FORMAT.md) and contains a 737,168-parameter network and its tokenizer. Width 128, four blocks, four heads, 128 tokens of context and a 502-token vocabulary. All three files total about 8.5 MiB. Keep the files in this directory tree alongside their inputs and expected outputs for verification.

## Run from the repository root

The first command needs only the Python standard library. It checks the data manifest, checks for overlapping training prompts, recounts results and runs the simple control rules. The second replays inference, including the full 810-case grid. The third starts with no checkpoints or generated study files and compares the recreated files byte for byte. Both model commands work in temporary directories.

```sh
python -B studies/lantern/verify.py
python -B studies/lantern/verify.py --replay
python -B studies/lantern/verify.py --train
```

The original run used Python 3.12.16, CPU PyTorch 2.9.1 and NumPy 2.3.5. The scripts use the repository’s own Empress package. Exact reproducibility across CPU types and package versions is untested. The low-level scripts under [source](source/) write into the working directory. Use the wrapper above to keep the checked-in evidence intact.

## The creative choice

The [first lesson](artifacts/lessons.json) included ten short review questions, two-line evidence exercises and eight examples for each of three creative questions. Seed 7332 and temperature 0.94 produced the [saved answers](artifacts/invitation.json). All three matched training options. Sampling used the full vocabulary. We chose to keep the three replies together. The [independent sampler](source/invitecheck.py) compares the 20 generated token IDs, including the three end markers, and checks uptake in the guest prompt. Only the studio request text and digest of the full request are included.

The museum facts came from [The Met](https://www.metmuseum.org/art/collection/search/11120), [MFA Boston](https://collections.mfa.org/objects/254831) and the [National Museum of Asian Art](https://asia.si.edu/whats-on/exhibitions/an-american-in-london-whistler-and-the-thames/). The studio team consulted the sources and supplied the records. Empress neither browsed the sources nor judged the image. A correct recitation of a taught review answer is evidence of recall.

## What transferred?

The [retention check](transfer_check.py) asks the same questions of each saved model. The text scores below agree under both decoded equality and canonical token equality with an end marker.

| Checkpoint | Correct text rows / 234 | Distinct prompts / 149 | Rehearsed answers / 10 |
| --- | ---: | ---: | ---: |
| Apprentice | 100 | 75 | 10 |
| Reader | 116 | 73 | 10 |
| Field study | 61 | 41 | 0 |

The second lesson raised the row count but lowered the distinct count. Several prompts repeat, and the diagnostic set had already been inspected. Even the 18 museum cases reuse evidence pairs seen with other claims. The final lesson increased performance on its own coded exercise from 28 to 82 of 140, while the text checks deteriorated. An incomplete rule that ignores the value still got 84 of 140. See the [coded exercise](fieldstudy.md), [control results](evidence/field-controls.txt) and [publication review](../REVIEW.md).

## Evidence

- [Inputs and original logs](artifacts/) include classroom prompts, model replies, rejected answers and training pairs. [Run receipts](evidence/) include timing, loss samples and independent replays.
- [SHA256SUMS](SHA256SUMS) covers source, data and evidence. It detects accidental changes against this revision. It does not authenticate authorship.
- The coded grid already contains the 140 project cases. The study is public and exploratory. Do not use it for blind tests or to select the sealed release candidate.
