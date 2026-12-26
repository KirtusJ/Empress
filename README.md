<picture>
  <source media="(prefers-color-scheme: dark)" srcset="design/dark.png">
  <source media="(prefers-color-scheme: light)" srcset="design/light.png">
  <img alt="Empress" src="design/light.png" width="720">
</picture>

# A small language model for checking claims against evidence

Empress weighs a claim against numbered lines of evidence. She estimates how well they support it. Her mascot is Charlotte, the penguin in the pink and silver crown. Empress belongs to [the Emperor family](https://github.com/KirtusJ/Emperor-Family).

**Status: under construction.** The [sealed comparison](acr/G3-challenge-map.md) has yet to select a reference checkpoint. Three [experimental studio checkpoints](studies/lantern/) are available for reproducibility. They use a separate curriculum and are ineligible for that selection.

## What is here so far

| Path | Contents |
| --- | --- |
| [`design/`](design/README.md) | Charlotte, her crown and the Empress wordmarks |
| [`empress/`](empress/) | The network (reference implementation), tokenizer, weight-file reader and writer, record assembly, generated exercises, training and measurement |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | The network, defined exactly |
| [`docs/FORMAT.md`](docs/FORMAT.md) | The checkpoint and tokenizer formats |
| [`docs/RECORDS.md`](docs/RECORDS.md) | How evidence, claims and findings are laid out |
| [`data/library.json`](data/library.json) | The public-domain prose library, by address and digest |
| [`tests/`](tests/) | Tests, including a plain 64-bit implementation of the written specification |
| [`tools/`](tools/) | Data preparation and the experiment runner |
| [`acr/`](acr/) | The claim review: what is claimed, how each claim will be decided, and what was predicted beforehand |

## Supplemental studies

- [The Lantern Keeper](studies/lantern/) records a creative exercise, the three training stages, and two tests of what the model retained. On the coded exercise a simple field-only rule outscored the last checkpoint.
- [Residual shortcuts](studies/shortcut/) tests the generator using restricted inputs. It includes a public diagnostic set, its answer key and replay tools.
- [Publication review](studies/REVIEW.md) describes the controls and the limits of both studies. These files leave the original comparison plan and its training data unchanged.

## Run the tests

~~~sh
python -m pip install numpy torch pytest safetensors
python -m pytest -q tests
~~~

## Credits and licence

Direction and responsibility: Kirtus Justus. Original design, implementation and review record by Claude (Anthropic) at his direction. Supplemental studies and publication checks by ChatGPT (OpenAI) at his direction. No provider endorsement is implied. Software under the [MIT licence](LICENSE). The prose library consists of public-domain texts mirrored by the GITenberg project; it is fetched by digest and is not stored here.
