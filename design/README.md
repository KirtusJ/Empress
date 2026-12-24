# Empress artwork

Charlotte is an emperor penguin, like Emperor Lang, and of a finer build: a smaller, rounder head on a slender neck, and a smooth back where his has two cuts. The ring around her eye is drawn out a little to the back. The patch beside her head is narrow and pale with a rose-coloured edge, and the stripe on the bill is lilac. The stripe is [pink, orange or lilac](https://en.wikipedia.org/wiki/Emperor_penguin) in her kind.

![Charlotte emblem](mascot.png)

| Use | File | Size |
|---|---|---:|
| Transparent mascot | [Charlotte](mascot.png) | 512 × 512 |
| Small transparent icon | [Icon](icon.png) | 64 × 64 |
| Wordmark on a light ground | [Light](light.png) | 1440 × 360 |
| Wordmark on a dark ground | [Dark](dark.png) | 1440 × 360 |

Keep the proportions and clear space. Where she stands beside the Emperor she is smaller than he is, about 78 to 100. Use the icon when there is no room to read the name. Give a wordmark the accessible name “Empress”. Describe a standalone illustration by the bird it depicts.

| Colour | Value |
|---|---|
| Line and lettering | `#102437` |
| Back | `#4d5a96`, `#161f4a` |
| Patch | `#fff0c4`, `#ffc46b` |
| Bill | `#ffd4fb`, `#d77fd0` |
| Edge of patch and bill | `#ff9be6`, `#c2378f` |
| Ice edge | `#d6f4f5`, `#93cacc` |

[render.py](render.py) draws the four files from one set of contours and writes their digests. The line, the ice edge, the two grounds, the light, the lettering and the layout are those of the [family](https://github.com/KirtusJ/Emperor-Family/blob/main/brand/README.md). The typeface is Libre Bodoni Regular, under the SIL Open Font License. The font is an input and is not included here.

```sh
sha256sum --check --strict SHA256SUMS
```

## With her crown

![Emperor Lang and Charlotte face to face, each with a crown](../assets/emperor-and-empress.png)

This picture belongs to stories about the two. The emblem goes without a crown, as his does. Small, the two are told apart without it: three fresh readers named all 33 small emblems rightly, down to 16 pixels, though in some changed colours they were unsure ([how it was tried](https://github.com/KirtusJ/Emperor-Family/blob/main/acr/Questions.md)). They were language models and not people.

## Where the penguin stops

She has her place at the head of the README and in this folder. She stays out of what the model writes, its tests, its measurements, its formats and the claim review.

| Say | For |
|---|---|
| Empress | the model, and this project |
| Charlotte | the penguin, never the model |
| Emperor | [another project](https://github.com/KirtusJ/Emperor), which checks machine code |

Empress has nothing to do with the [Empress database](https://en.wikipedia.org/wiki/Empress_Embedded_Database), which has had the name since the 1980s. Where they could be mixed up, write “Empress, the language model”.

[Project overview](../README.md) · [License](../LICENSE)
