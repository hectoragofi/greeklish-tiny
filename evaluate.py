"""Score the models against the lookup-table design they replace.

    python evaluate.py            # writes report.md

Two questions are answered:

1. Word alone — held-out words, no sentence around them. Dictionary vs model.
2. In a sentence — held-out Tatoeba sentences, each word converted with and
   without its neighbours, so the effect of context is visible (τη/τι, στις/στης).
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np

from greeklish_tiny import phonology
from greeklish_tiny.data import load_lexicon, load_sentences, split_words, word_frequencies
from greeklish_tiny.infer import load_transcriber
from greeklish_tiny.vocab import strip_accents

WINDOW = 2
# Words whose Greek depends on the sentence, not on the spelling.
# Words whose Greek depends on the sentence, not on the spelling (unaccented,
# because that is what the comparison uses).
AMBIGUOUS = {"τη", "τι", "στης", "στις", "στη", "στι", "πως", "που", "η", "οι",
             "θα", "μια", "ποτε", "γιατι", "ως", "οτι"}


def eval_set(words: list[str], n: int, seed: int, typos: bool) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    picks = rng.sample(words, min(n, len(words)))
    return [(phonology.greeklish(w, rng, typos=typos), w) for w in picks]


def build_dictionary(words: list[str], per_word: int = 6) -> dict[str, str]:
    rng = random.Random(7)
    table: dict[str, str] = {}
    for w in words:
        for spelling in phonology.variants(w, per_word, rng, typos=False):
            table.setdefault(spelling.lower(), w)
    return table


def sentence_cases(sentences: list[list[str]], n: int, seed: int):
    """Held-out sentences -> (left as typed, word as typed, right as typed, expected)."""
    rng = random.Random(seed)
    cases = []
    while len(cases) < n:
        sent = sentences[rng.randrange(len(sentences))]
        i = rng.randrange(len(sent))
        left = [phonology.greeklish(w, rng, typos=False) for w in sent[max(0, i - WINDOW) : i]]
        right = [phonology.greeklish(w, rng, typos=False) for w in sent[i + 1 : i + 1 + WINDOW]]
        word = phonology.greeklish(sent[i], rng, typos=False)
        cases.append((left, word, right, sent[i]))
    return cases


def error_breakdown(pairs, preds) -> dict[str, float]:
    accent_only = letters = length = 0
    for (_, target), pred in zip(pairs, preds):
        if pred == target:
            continue
        if len(strip_accents(pred)) != len(strip_accents(target)):
            length += 1
        elif strip_accents(pred) == strip_accents(target):
            accent_only += 1
        else:
            letters += 1
    total = max(1, accent_only + letters + length)
    return {"accent_only": accent_only / total, "letters": letters / total, "length": length / total}


def score(pairs, preds) -> dict[str, float]:
    exact = sum(p == t for (_, t), p in zip(pairs, preds)) / len(pairs)
    loose = sum(strip_accents(p) == strip_accents(t) for (_, t), p in zip(pairs, preds)) / len(pairs)
    return {"exact": exact, "letters": loose}


def context_score(cases, preds) -> dict[str, float]:
    exact = sum(p == c[3] for c, (p, _) in zip(cases, preds)) / len(cases)
    loose = sum(strip_accents(p) == strip_accents(c[3]) for c, (p, _) in zip(cases, preds)) / len(cases)
    return {"exact": exact, "letters": loose}


def ambiguous_score(cases, preds) -> tuple[dict[str, float], int]:
    keep = [(c, p) for c, (p, _) in zip(cases, preds) if strip_accents(c[3]) in AMBIGUOUS]
    if not keep:
        return {"exact": 0.0, "letters": 0.0}, 0
    exact = sum(p == c[3] for c, p in keep) / len(keep)
    loose = sum(strip_accents(p) == strip_accents(c[3]) for c, p in keep) / len(keep)
    return {"exact": exact, "letters": loose}, len(keep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--sentences", type=int, default=2500)
    ap.add_argument("--out", default="report.md")
    ap.add_argument("--skip-dictionary", action="store_true")
    args = ap.parse_args()

    words = load_lexicon()
    _, val_words = split_words(words)
    freqs = dict(zip(words, word_frequencies(words)))

    backends = {}
    for name, path in [("mono", "checkpoints/mono_ctx.pt"), ("seq2seq", "checkpoints/tiny.pt")]:
        if Path(path).exists():
            backends[name] = load_transcriber(path, backend="mono" if name == "mono" else "seq2seq", device="cpu")
            print(f"loaded {name}", flush=True)

    regimes = {
        "clean spellings": eval_set(val_words, args.n, seed=11, typos=False),
        "with typos": eval_set(val_words, args.n, seed=12, typos=True),
    }
    common = [p for p in regimes["clean spellings"] if freqs.get(p[1], 0) >= 4.5]
    if len(common) > 200:
        regimes["common words only"] = common

    table: dict[str, str] = {}
    if not args.skip_dictionary:
        t0 = time.perf_counter()
        table = build_dictionary(words)
        print(f"dictionary: {len(table):,} spellings ({time.perf_counter()-t0:.0f}s)", flush=True)

    rows: list[tuple[str, str, dict]] = []
    samples: list[tuple[str, str, str, str]] = []
    for regime, pairs in regimes.items():
        spellings = [s for s, _ in pairs]
        if table:
            rows.append((regime, "dictionary (el.txt style)", score(pairs, [table.get(s.lower(), s) for s in spellings])))
        for name, backend in backends.items():
            preds = [p for p, _ in backend.convert_words(spellings)]
            rows.append((regime, f"model: {name}", score(pairs, preds)))
            if regime == "clean spellings":
                for (sp, target), pred in list(zip(pairs, preds))[:8]:
                    samples.append((name, sp, target, pred))

    # --- in a sentence -------------------------------------------------------
    held_out = [s for i, s in enumerate(load_sentences()) if i % 10 == 3]
    cases = sentence_cases(held_out, args.sentences, seed=17)
    print(f"held-out sentences: {len(held_out)} | cases {len(cases)}", flush=True)

    ctx_rows = []
    mono = backends.get("mono")
    if mono:
        alone = mono.convert_context([([], c[1], []) for c in cases])
        live = mono.convert_context([(c[0], c[1], []) for c in cases])
        full = mono.convert_context([(c[0], c[1], c[2]) for c in cases])
        for label, preds in [("no context", alone), ("left context only (live typing)", live), ("left + right context", full)]:
            ctx_rows.append((label, context_score(cases, preds)))
            amb, n_amb = ambiguous_score(cases, preds)
            ctx_rows[-1] += (n_amb,)
            print(f"  {label:34s} {ctx_rows[-1][1]['exact']:.1%} | ambiguous {amb['exact']:.1%} (n={n_amb})", flush=True)
        if table:
            dict_preds = [(table.get(c[1].lower(), c[1]), 1.0) for c in cases]
            ctx_rows.insert(0, ("dictionary (no context)", context_score(cases, dict_preds),
                                ambiguous_score(cases, dict_preds)[1]))

    # --- latency -------------------------------------------------------------
    lat_lines = []
    for name, backend in backends.items():
        probe = ["kalimera", "efxaristo", "Parakalw", "anthrwpos", "spiti", "kaneis", "theloume"] * 6
        backend.convert_words(probe[:5])
        times = []
        for w in probe:
            t = time.perf_counter()
            backend.convert_words([w])
            times.append((time.perf_counter() - t) * 1000)
        lat_lines.append(f"| {name} | {np.median(times):.2f} ms | {np.percentile(times, 95):.2f} ms |")

    lines = ["# Greeklish -> Greek: tiny models vs the lookup table", ""]
    lines.append(f"Word-level regimes use held-out words (n={args.n}); sentence numbers use "
                 f"{len(cases)} words from {len(held_out)} sentences never seen in training.")
    lines.append("")
    lines.append("## One word at a time")
    lines.append("")
    lines.append("| regime | system | exact (tonos included) | letters only |")
    lines.append("|---|---|---|---|")
    for regime, system, s in rows:
        lines.append(f"| {regime} | {system} | {s['exact']:.1%} | {s['letters']:.1%} |")
    lines.append("")
    if ctx_rows:
        lines.append("## Inside a sentence (same words, with and without neighbours)")
        lines.append("")
        lines.append("| input given to the model | exact | letters only | ambiguous function words (τη/τι, στις/στης, πως/πώς …) |")
        lines.append("|---|---|---|---|")
        for row in ctx_rows:
            label, s = row[0], row[1]
            n_amb = row[2] if len(row) > 2 else 0
            amb_cell = "—" if not n_amb else format(s["exact"], ".0%") + f" of {n_amb}"
            lines.append(f"| {label} | {s['exact']:.1%} | {s['letters']:.1%} | {amb_cell} |")
        lines.append("")
    lines.append("## What the misses look like (clean spellings)")
    lines.append("")
    lines.append("| model | accent placed wrong | wrong letters | wrong length |")
    lines.append("|---|---|---|---|")
    clean = regimes["clean spellings"]
    for name, backend in backends.items():
        preds = [p for p, _ in backend.convert_words([s for s, _ in clean])]
        b = error_breakdown(clean, preds)
        lines.append(f"| {name} | {b['accent_only']:.0%} | {b['letters']:.0%} | {b['length']:.0%} |")
    lines.append("")
    lines.append("## Latency (CPU, one word at a time, Python wrapper)")
    lines.append("")
    lines.append("| model | median | p95 |")
    lines.append("|---|---|---|")
    lines.extend(lat_lines)
    lines.append("")
    lines.append("## Sample conversions (word alone)")
    lines.append("")
    lines.append("| model | typed | expected | output |")
    lines.append("|---|---|---|---|")
    for name, sp, target, pred in samples[:24]:
        mark = "" if pred == target else " ✗"
        lines.append(f"| {name} | `{sp}` | {target} | {pred}{mark} |")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwritten -> {args.out}")


if __name__ == "__main__":
    main()
