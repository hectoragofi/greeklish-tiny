# greeklish-tiny

A ~1M-parameter character model that turns Greeklish into properly accented Greek,
offline, in one forward pass per word — and it reads the sentence around each word,
so τη/τι and για/για are decided by context instead of a guess.

`pira to vivlio gia ti douleia` → **πήρα το βιβλίο για τη δουλειά**
(the same `ti` two words earlier in `ti kaneis` still becomes **τι**)

## Why

A lookup table of pre-written spellings is instant and always correctly accented
for the words it contains, and hopeless for everything else: Greeklish has no
standard spelling, so `efcharisto`, `efxaristo`, `euxaristo` and `efharisto` are
four keys for one word, and no table can tell `ti` (τι) from `ti` (τη) at all —
the spelling is identical, only the sentence differs.

This model learns the mapping. On held-out words it beats a 2.6M-entry table by
9 points; with the words around it, by 32.

## Results

Held-out words and held-out sentences only — nothing below was seen in training
(`report.md`, regenerate with `python evaluate.py`):

| input given to the model | exact (tonos included) | letters only | ambiguous function words (τη/τι, στις/στης, πως/πώς) |
|---|---|---|---|
| dictionary table, no context | 64.6% | 83.7% | 65% |
| model, word alone | 85.8% | 96.4% | 86% |
| model, left context only (live typing) | 94.7% | 98.2% | 95% |
| **model, left + right context** | **96.8%** | **98.7%** | **97%** |

Word alone, on 3000 held-out words: dictionary 77.1%, model 86.0% (91.5% letters),
82.1% when the typist fumbles keys.

`python context_check.py` shows the effect on hand-written sentences:

```
pira ena vivlio gia ti douleia
expected   πήρα ένα βιβλίο για τη δουλειά
alone      πήρα ένα βιβλίο γιά τί δουλειά
with ctx   πήρα ένα βιβλίο για τη δουλειά
```

| | params | graph | CPU, batch 1 | notes |
|---|---|---|---|---|
| mono-context (default) | 1.10M | 4.4 MB fp32 / 1.2 MB int8 | 0.67 ms/word in ONNX Runtime | one pass per word |
| seq2seq (first attempt) | 4.01M | 22 MB fused | 52 ms/word | lost on quality *and* speed |

## How it works

```
για | <την> | βοήθεια        <- the two words either side, as typed, plus the target
        │
        ├─ char encoder: embeddings + 2 conv layers + 2 transformer layers
        │
        └─ one label per character of the target ──► constrained decode ──► Greek
             ('ch'→χ, 'ou'→ου, ''→nothing)              ├─ at most one tonos per word
                                                        └─ final σ → ς, always
```

Each character of the target word is labelled with the 0–2 Greek characters it
stands for, so the whole word converts in a single forward pass — no decoder
loop, no beam search, no KV cache. Separators (`|`) and angle brackets (`< >`)
mark which characters are context and which are the word being converted; only
the latter contribute to the loss.

What carries the accuracy:

- **Synthetic spellings.** 610,390 correctly accented Greek words (LibreOffice
  `el_GR`) are rendered into Greeklish by a weighted rule set
  (`greeklish_tiny/phonology.py`) that produces every spelling people type:
  η→i/h, χ→ch/x/h, ευ→eu/ev/ef, plus doubled keys and dropped letters.
- **Real word order.** 43k Greek sentences (Tatoeba) supply the context: the
  model sees genuine neighbours, and the right-hand side is dropped at random
  during training so it works while the next word is still being typed.
- **A complete word list.** `el_GR` contains no clitics at all — no στις, της,
  δεν, θα — so those are added from the sentence corpus, weighted up, otherwise
  the model only ever met them as context and invented accented spellings.
- **Constrained decoding.** At most one tonos per word and ς only word-finally,
  enforced with a two-state Viterbi over the labels.
- **Pad-invariant architecture.** Convolutions read neighbours, so padding is
  re-zeroed after every stage; otherwise a word's conversion depends on what else
  is in the batch (single-word inference disagreed with batched by 18 points
  before this was fixed).

## Data

Neither corpus is committed; both are one command away.

```bash
mkdir -p data && cd data
curl -LO https://raw.githubusercontent.com/LibreOffice/dictionaries/master/el_GR/el_GR.dic   # 10 MB, cp1253
curl -LO https://downloads.tatoeba.org/exports/per_language/ell/ell_sentences.tsv.bz2       # 0.5 MB
mv ell_sentences.tsv.bz2 ell.tsv.bz2
```

Word list: LGPL-3.0/MPL-2.0 (LibreOffice). Sentences: CC-BY 2.0 FR (Tatoeba) —
attribution is required, and `NOTICE.md` records it.

## Layout

```
greeklish_tiny/phonology.py   Greek → Greeklish rules, with alignment
greeklish_tiny/mono.py        the model, label vocab, context framing, decode
greeklish_tiny/data.py        lexicon, sentences, samplers, batch building
greeklish_tiny/infer.py       runtime: text in, Greek out, with a context window
greeklish_tiny/model.py       the seq2seq alternative
train_mono.py                 trains it (~25 min on a 4060)     --context for the shipped model
train.py                      trains the seq2seq model
evaluate.py                   scores everything, writes report.md
export_onnx.py                ONNX fp32 + int8, verifies, reports latency
context_check.py              sentence-level before/after demonstration
tune_decode.py, tune_ctx.py   the two decode-prior experiments, with numbers
demo/                         the bench page (runs the model in the browser)
integrations/greekflow/       C# / ONNX Runtime converter for the tray app
```

## Use it

```bash
python -m greeklish_tiny.infer "pira to vivlio gia ti douleia"
python -m greeklish_tiny.infer --show-confidence "den ksero ti na kano"
python context_check.py
```

Retrain:

```bash
python train_mono.py --context --context-prob 0.5 --epochs 6 --steps-per-epoch 3500
python export_onnx.py --checkpoint checkpoints/mono_ctx.pt
```

Serve the bench page (HTTP, not `file://`, so the model can be fetched):

```bash
python demo/fetch_vendor.py                   # onnxruntime-web, not committed
python -m http.server 8000 --directory demo   # then open http://localhost:8000
```

In GreekFlow, pass the neighbours at the word boundary:

```csharp
var before = LastTypedWords(2);
if (_converter.TryConvert(word, before, out var greek)) ReplaceLastToken(greek);
```

`integrations/greekflow/GreeklishConverter.cs` has the whole thing, including the
Viterbi decode, so the tray app's output matches this repo exactly.

## Known limits

- **στης / στις and της / τις are still shaky.** The spelling is identical and the
  model sometimes invents an accent (`στής`, which is not a word). A 4k-word
  frequency list was tried as a decode-time arbiter and did not help (97.00% vs
  96.75% — noise — and it overruled one correct `τις` with `τίς`), so it was
  removed rather than shipped. The real fix is more Greek text than Tatoeba's
  43k sentences.
- **Digits are not in the alphabet**, so `στις 8` gets no useful lookahead; the
  number after the word is invisible to the model.
- **Names and brand words** are unconvertible by design: keep an English/preserve
  list in front of the model (GreekFlow already has `en.txt` and `names.txt`).
- **Context can revise earlier words.** Because the page re-converts the whole
  text, the word before the one you are typing may flip once the next word lands.
  That is the ambiguity being resolved, not a glitch.
