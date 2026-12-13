# Third-party data and tools

The code in this repository is MIT (see `LICENSE`). The trained weights and the
training pipeline depend on the following, which are **not** redistributed here.

## Greek word list (training targets, word-alone accuracy)

LibreOffice Greek spelling dictionary, `el_GR` — 610,390 accented inflected forms.

- Project: https://github.com/LibreOffice/dictionaries
- License: LGPL-3.0 / MPL-2.0 (dual, per the dictionary's header)

Files generated from it (`data/el_GR.dic`, `checkpoints/`) are ignored by git and
produced locally by the reader.

## Greek sentences (context training, sentence-level accuracy)

Tatoeba Greek sentences — 43,291 sentences, 254,591 tokens.

- Project: https://tatoeba.org — export: https://downloads.tatoeba.org/exports/per_language/ell/
- License: CC-BY 2.0 FR, attribution required

The sentence data is downloaded at build time and never committed. The model was
trained on it; if you redistribute the weights, keep this attribution.

## ONNX Runtime

- onnxruntime / onnxruntime-web — MIT, https://github.com/microsoft/onnxruntime
- `demo/fetch_vendor.py` downloads the browser build on demand; it is not vendored
  into this repository.

## Fonts

The demo page asks for Palatino Linotype / Cambria / Georgia and Cascadia Mono /
Consolas, all resolved locally by the operating system. Nothing is bundled.
