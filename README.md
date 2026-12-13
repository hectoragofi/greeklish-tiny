<div align="center">

# greeklish-tiny

**Greeklish → Greek, in one forward pass per word, with the sentence taken into account.**

`kalimera ti kaneis` → **καλημέρα τι κάνεις** &nbsp;·&nbsp; `gia ti douleia` → **για τη δουλειά**

![MIT](https://img.shields.io/badge/license-MIT-191510)
![params](https://img.shields.io/badge/params-1.1M-191510)
![model](https://img.shields.io/badge/model-4.4%20MB%20ONNX-191510)
![runtime](https://img.shields.io/badge/runtime-ONNX%20%7C%20browser%20%7C%20C%23-191510)
![no network](https://img.shields.io/badge/network-none%20at%20runtime-191510)

</div>

![The bench page: Greeklish on the left, Greek on the right, per-word confidence below](docs/bench.png)

<sub>The bench page. Two rows read `ti`, and they convert differently — `τι` in a question, `τη` as an article — because each word is converted with its neighbours.</sub>

## The problem

Greeklish has no standard spelling. `efcharisto`, `efxaristo`, `euxaristo` and
`efharisto` are the same word, and a lookup table needs a key for each. Worse,
the same spelling is sometimes two different words: `ti` is **τι** ("what") or
**τη** ("the", accusative). No table can tell them apart, because the spelling is
identical and only the sentence knows.

This is a 1.1M-parameter character model that learns the mapping instead —
including the accented form — and reads the two words either side of each word it
converts.

## Results

Held-out words and held-out sentences; nothing below was seen in training
([`report.md`](report.md), regenerate with `python evaluate.py`).

| input given to the model | exact (tonos included) | letters only | ambiguous function words<br><sub>τη/τι, στις/στης, πως/πώς</sub> |
|---|---|---|---|
| dictionary table, no context | 64.6% | 83.7% | 65% |
| model, word alone | 85.8% | 96.4% | 86% |
| model, left context only <sub>(live typing)</sub> | 94.7% | 98.2% | 95% |
| **model, left + right context** | **96.8%** | **98.7%** | **97%** |

Word alone, against the design it replaces: dictionary 77.1%, model 86.0%
(91.5% on letters), 82.1% when the typist fumbles keys.

| | params | graph | CPU, batch 1 |
|---|---|---|---|
| **mono-context** (shipped) | 1.10M | 4.4 MB fp32 · 1.2 MB int8 | 0.67 ms/word |
| seq2seq <sub>(first attempt, kept for comparison)</sub> | 4.01M | 22 MB | 52 ms/word |

## How it works

```
για | <την> | βοήθεια        ← two words either side, as typed, plus the target
        │
        ├─ char encoder: embeddings + 2 conv layers + 2 transformer layers
        │
        └─ one label per typed character ──► constrained decode ──► Greek
             ch→χ, ou→ου, ''→nothing            ├─ at most one tonos per word
                                                └─ final sigma is always ς
```

Each character gets a label of 0–2 Greek characters, so a whole word converts in
a single pass — no decoder loop, no beam search, no KV cache, nothing to warm up.
The separators (`|`) and brackets (`< >`) tell the model which characters are
context and which are the word being converted; only the latter are supervised.

What makes it accurate:

- **Synthetic spellings.** 610,390 accented Greek words are rendered into
  Greeklish by a weighted rule set ([`phonology.py`](greeklish_tiny/phonology.py))
  covering what people actually type: η→i/h, χ→ch/x/h, ευ→eu/ev/ef, plus doubled
  and dropped keys. The model learns to invert the distribution instead of
  enumerating it.
- **Real word order.** 43k Greek sentences (Tatoeba) supply the context. The
  right-hand side is dropped at random during training, so the model works while
  the next word is still being typed — that is the 94.7% row above.
- **A complete word list.** Greek spelling dictionaries contain no clitics at all
  — no στις, της, δεν, θα — so those are added from the sentence corpus,
  weighted up. Without them the model only met them as context and invented
  accented spellings.
- **Constrained decoding.** At most one tonos per word, ς only word-finally,
  enforced with a two-state Viterbi over the labels.
- **Pad invariance.** Convolutions read neighbours, so padding is re-zeroed after
  every stage. Before that fix, a word's conversion depended on what else was in
  the batch — single-word inference disagreed with batched by 18 points.

## Quickstart

The model is committed, so a clone converts text immediately:

```bash
git clone https://github.com/hectoragofi/greeklish-tiny
cd greeklish-tiny
pip install onnxruntime torch numpy        # torch only for the tokenizer helpers

python -m greeklish_tiny.infer "pira to vivlio gia ti douleia"
# πήρα το βιβλίο για τη δουλειά
```

The bench page — no build step, no framework:

```bash
python demo/fetch_vendor.py                # onnxruntime-web, 11 MB, not committed
python -m http.server 8000                 # then open http://localhost:8000/demo/
```

Try `ti kaneis; pira to vivlio gia ti douleia` and watch the two `ti` resolve
differently. The `keep as typed below` slider sets how confident the model must
be before it replaces a word.

## Training your own

```bash
# data (see "Data" below), then
python train_mono.py --context --context-prob 0.5 --epochs 6 --steps-per-epoch 3500
python export_onnx.py --checkpoint checkpoints/mono_ctx.pt   # fp32 + int8 + vocab sidecar
python evaluate.py                                           # rewrites report.md
python context_check.py                                      # before/after on sentences
```

~25 minutes on one RTX 4060. `tune_decode.py` and `tune_ctx.py` are the two decode
prior experiments, kept because their numbers decided the defaults.

## Data

Neither corpus is committed; both are one command away. Licences and attribution
are in [`NOTICE.md`](NOTICE.md).

```bash
mkdir -p data && cd data
curl -LO https://raw.githubusercontent.com/LibreOffice/dictionaries/master/el_GR/el_GR.dic  # 10 MB, cp1253
curl -LO https://downloads.tatoeba.org/exports/per_language/ell/ell_sentences.tsv.bz2      # 0.5 MB
mv ell_sentences.tsv.bz2 ell.tsv.bz2 && cd ..
```

The word list is LGPL-3.0/MPL-2.0 (LibreOffice); the sentences are CC-BY 2.0 FR
(Tatoeba) and require attribution.

## Layout

```
greeklish_tiny/phonology.py   Greek → Greeklish rules, with character alignment
greeklish_tiny/mono.py        the model, label vocab, context framing, Viterbi decode
greeklish_tiny/data.py        lexicon, sentences, samplers, batch building
greeklish_tiny/infer.py       runtime: text in, Greek out, ONNX or torch backend
models/                       the shipped ONNX graph + vocab sidecar
train_mono.py                 trains it                       evaluate.py  scores it
export_onnx.py                fp32 + int8, verifies, times it  report.md    the numbers
context_check.py              sentence-level before/after      demo/        the bench page
integrations/greekflow/       C# converter for a Windows tray app
```

## In the tray app

`integrations/greekflow/GreeklishConverter.cs` is a drop-in for a keyboard hook:
load once, call at the word boundary, keep the Greeklish when the model is unsure.

```csharp
var before = LastTypedWords(2);
if (_converter.TryConvert(word, before, out var greek)) ReplaceLastToken(greek);
```

It implements the same Viterbi decode as this repo, so the tray app and the bench
agree word for word.

## Honest limits

- **στης / στις and της / τις stay shaky.** The spelling is identical and the model
  sometimes invents an accent (`στής`, not a word). A 4k-word frequency list as a
  decode-time arbiter was measured and did not help — 97.00% vs 96.75%, noise — and
  it overruled one correct `τις` with `τίς`, so it was removed rather than shipped.
  The real fix is more Greek text than Tatoeba's 43k sentences.
- **Digits are outside the alphabet,** so `στις 8` gets no lookahead: the number
  after the word is invisible to the model.
- **Names and brand words** are unconvertible by design — keep an English/preserve
  list in front of it (the tray app already has `en.txt` and `names.txt`).
- **Context revises earlier words.** The page re-converts the whole text, so the
  word before the one you are typing may flip once the next word lands. That is
  the ambiguity being resolved, not a glitch.

## Licence

MIT for the code — see [`LICENSE`](LICENSE). Third-party data and tools are
credited in [`NOTICE.md`](NOTICE.md).
