# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

One user: the person who is building this model. They are at their own machine,
testing whether a tiny model can render Greeklish as correctly accented Greek,
word by word, and judging where it fails.

## Product Purpose

A bench for the Greeklish -> Greek model. Typing in the left pane converts the
same text in the right pane on every keystroke, and the page exposes the numbers
that decide whether the model is good enough to ship inside a typing app:
per-word confidence, per-word latency, and what was left unconverted.

Success means the user can paste or type a sentence and instantly see both the
Greek result and the evidence behind it.

## Positioning

The conversion is done by a ~1M-parameter character model running in the page
via ONNX Runtime Web, one forward pass per word, no server and no network. Every
other Greeklish tool is a lookup table of pre-written spellings; this page exists
to show what the model does with words and spellings the table never had.

## Operating Context

Served locally (`python -m http.server`) so the model files load without CORS
trouble. Used in short bursts while tuning training runs: type a sentence, look
at confidence and latency, spot the words that failed.

## Confirmed requirements

- One page, two panes: Greeklish typed on the left, Greek out on the right.
- Sentence level: it must handle whole sentences, not single words.
- A working bench, not a marketing page.
- Full readout: model identity, per-word confidence, per-word latency.

## Open decisions

- The seq2seq model is not offered in the page: it lost on quality and speed, and
  a backend switch would only add a second answer to the same question.
