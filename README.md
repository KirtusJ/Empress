<picture>
  <source media="(prefers-color-scheme: dark)" srcset="design/dark.png">
  <source media="(prefers-color-scheme: light)" srcset="design/light.png">
  <img alt="Empress" src="design/light.png" width="720">
</picture>

# A small language model for checking claims against evidence

Empress is given a claim and numbered lines of evidence. She is meant to answer with one word, `SUPPORTED`, `REFUTED` or `UNRESOLVED`, and with the lines that decide it. She belongs to [the Emperor family](https://github.com/KirtusJ/Emperor-Family). The other four members check by fixed rules. Empress is a language model and estimates, so her answer is a reason to look and never a proof.

**Status: under construction.** This repository is being built in the open under a claim review. The code here runs and is tested; no trained checkpoint has been released yet, and nothing below should be read as a statement about what a trained Empress can do.

## What is here so far

| Path | Contents |
| --- | --- |
| [`empress/`](empress/) | The network (reference implementation), tokenizer, weight-file reader and writer, record assembly, generated exercises, training and measurement |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | The network, defined exactly |
| [`docs/FORMAT.md`](docs/FORMAT.md) | The checkpoint and tokenizer formats |
| [`docs/RECORDS.md`](docs/RECORDS.md) | How evidence, claims and findings are laid out |
| [`data/library.json`](data/library.json) | The public-domain prose library, by address and digest |
| [`tests/`](tests/) | Tests, including a plain 64-bit implementation of the written specification |
| [`tools/`](tools/) | Data preparation and the experiment runner |
| [`design/`](design/README.md) | The artwork, and the penguin in it |
| [`acr/`](acr/) | The claim review: what is claimed, how each claim will be decided, and what was predicted beforehand |

## Run the tests

~~~sh
python -m pip install numpy torch pytest safetensors
python -m pytest -q tests
~~~

## Credits and licence

Direction and responsibility: Kirtus Justus. Design, implementation and review record: Claude (Anthropic), at his direction; no endorsement by Anthropic is implied. The artwork is by Claude 2, another session of Claude. Software under the [MIT licence](LICENSE). The prose library consists of public-domain texts mirrored by the GITenberg project; it is fetched by digest and is not stored here.
