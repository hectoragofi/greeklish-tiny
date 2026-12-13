# Design

<!-- impeccable:design-schema 1 -->

## Surface

`demo/index.html` — the Greeklish bench. Mode: Operate. One page, two panes of
text with an evidence table underneath.

## World

A typographic measurement bench: warm paper, ink, hairlines, no containers. The
Greek output is the only thing allowed to be decorative; everything else is
instrumentation. The page earns its authority by showing numbers next to the
letters rather than by styling the letters.

## Surface and colour

| token | value | use |
|---|---|---|
| `--paper` | `#f5f0e6` | page surface, also the textarea and output background |
| `--ink` | `#191510` | primary text |
| `--ink-soft` | `#5d5443` | secondary text, bar fill (6.6:1 on paper) |
| `--ink-faint` | `#6b6152` | labels and hints (5.4:1 on paper) |
| `--rule` | `rgba(25,21,16,.14)` | hairlines, table rules, bar tracks |
| `--rule-strong` | `rgba(25,21,16,.28)` | pane divisions, header rule, threshold tick |
| `--accent` | `#8c2f22` | word mark, kept-as-typed marks, focus rings, low confidence |

Light paper is chosen from the use scene: a person reading Greek text on a
laptop in ordinary room light. No dark mode; the page is a single sheet.

## Type

- Greek and Greeklish: `"Palatino Linotype", Palatino, Cambria, Georgia, serif`.
  Both panes share one size clamp (`1.12rem → 1.34rem`) and one line-height
  (`1.66`) so the two scripts sit line-to-line as parallel text.
- Measurement, labels, and typed text in tables: `"Cascadia Mono", Consolas,
  "SF Mono", ui-monospace`. Monospace is used only for machine numbers and for
  the typed source column, never as decoration.
- Labels are `0.66rem` mono, `0.14em` tracking, uppercase. A pane gets one label,
  not an eyebrow stack.

## Composition

Header rule, then a three-column grid (`1fr 1px 1fr`) whose middle column is the
pane division, then a full-width readout below a heavier rule. No cards, no
shadows, no rounded containers; separation comes from rules and space. Panes
carry `2rem` side padding and `1.5rem` vertical rhythm.

## Small screens

Below 820px the two panes stack, the header becomes a column (the long title
clause is dropped so it cannot widen the page), pane hints are hidden, and the
typed column leaves the readout table — the typist already knows what they typed.

## Motion

One authored moment: a word that changed since the last keystroke fades in from
a pale accent wash over 300 ms (`cubic-bezier(.16,1,.3,1)`), and its readout row
flashes once. Confidence fills animate over 260 ms. All of it collapses under
`prefers-reduced-motion`.

## States

- Loading: the spec strip reads `loading…` until the session resolves.
- Empty: the output pane holds one italic line telling the user what fills it.
- Error: a bordered banner in accent type names the failure (missing vendor
  folder, or opened over `file://`) and gives the exact command to fix it.
- Low confidence: the word keeps its as-typed spelling in mono at 0.8 em, is
  underlined in accent, and its row shows `left as typed`.
- Hover/focus: a word reveals `typed → greek · confidence · ms` in its title and
  is keyboard focusable; buttons and the slider have visible focus rings.

## Behaviour that must survive

- Conversion is per word, on a 90 ms debounce, and never touches punctuation,
  digits, whitespace, or text that is already Greek.
- Every word is converted with the two words either side of it (as typed) fed
  into the model, which is what decides τη/τι. The pane hint says so.
- The threshold slider decides when a word is left as typed, and the tick in
  every confidence bar moves with it.
- `time 200 words` measures real per-word latency in the browser and reports
  median and p95; it is a measurement, not an animation.
