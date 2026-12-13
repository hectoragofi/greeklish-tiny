"""Greek -> Greeklish rendering rules.

Greeklish has no standard orthography: the same Greek word gets typed several
ways (efcharisto / efxaristo / euxaristo / efharisto).  So instead of emitting a
single transliteration we emit a *distribution* over plausible spellings, which
is what the model has to learn to invert.

Everything here is deliberately rule-based and dependency-free: it is also the
specification of what "Greeklish" means for this project.
"""

from __future__ import annotations

import random
from typing import Iterable

# --- (greek, [(latin, weight), ...]) ---------------------------------------
# Multi-character patterns are matched before single characters.

DIGRAPHS: dict[str, list[tuple[str, int]]] = {
    "ου": [("ou", 85), ("u", 15)],
    "ού": [("ou", 85), ("u", 15)],
    "οι": [("oi", 62), ("i", 38)],
    "οί": [("oi", 62), ("i", 38)],
    "ει": [("ei", 62), ("i", 38)],
    "εί": [("ei", 62), ("i", 38)],
    "αι": [("ai", 62), ("e", 38)],
    "αί": [("ai", 62), ("e", 38)],
    "αυ": [("au", 38), ("av", 34), ("af", 28)],
    "αύ": [("au", 38), ("av", 34), ("af", 28)],
    "ευ": [("eu", 34), ("ev", 38), ("ef", 28)],
    "εύ": [("eu", 34), ("ev", 38), ("ef", 28)],
    "ηυ": [("iu", 50), ("iv", 25), ("if", 25)],
    "υι": [("yi", 55), ("i", 45)],
    "αϊ": [("ai", 100)],
    "εϊ": [("ei", 75)],
    "οϊ": [("oi", 75)],
    "αΐ": [("ai", 100)],
    "εΐ": [("ei", 100)],
    "οΐ": [("oi", 100)],
    "μπ": [("mp", 52), ("b", 34), ("mb", 14)],
    "ντ": [("nt", 52), ("d", 30), ("nd", 18)],
    "γκ": [("gk", 44), ("g", 40), ("ng", 16)],
    "γγ": [("ng", 50), ("gk", 24), ("gg", 26)],
    "γχ": [("nch", 55), ("gch", 25), ("gh", 20)],
    "τσ": [("ts", 94), ("tz", 6)],
    "τζ": [("tz", 88), ("j", 12)],
}

SINGLES: dict[str, list[tuple[str, int]]] = {
    "α": [("a", 100)],
    "ά": [("a", 100)],
    "β": [("v", 88), ("b", 12)],
    "γ": [("g", 94), ("gh", 6)],
    "δ": [("d", 78), ("dh", 22)],
    "ε": [("e", 100)],
    "έ": [("e", 100)],
    "ζ": [("z", 100)],
    "η": [("i", 72), ("h", 28)],
    "ή": [("i", 72), ("h", 28)],
    "θ": [("th", 100)],
    "ι": [("i", 100)],
    "ί": [("i", 100)],
    "κ": [("k", 100)],
    "λ": [("l", 100)],
    "μ": [("m", 100)],
    "ν": [("n", 100)],
    "ξ": [("ks", 68), ("x", 32)],
    "ο": [("o", 96), ("w", 4)],
    "ό": [("o", 96), ("w", 4)],
    "π": [("p", 100)],
    "ρ": [("r", 100)],
    "σ": [("s", 100)],
    "ς": [("s", 100)],
    "τ": [("t", 100)],
    "υ": [("i", 44), ("y", 36), ("u", 20)],
    "ύ": [("i", 44), ("y", 36), ("u", 20)],
    "φ": [("f", 86), ("ph", 14)],
    "χ": [("ch", 60), ("x", 25), ("h", 11), ("kh", 4)],
    "ψ": [("ps", 100)],
    "ω": [("o", 84), ("w", 16)],
    "ώ": [("o", 84), ("w", 16)],
    "ϊ": [("i", 100)],
    "ϋ": [("i", 100)],
    "ΐ": [("i", 100)],
    "ΰ": [("i", 100)],
}

_SINGLES = {k: v for k, v in SINGLES.items() if len(k) == 1}
_DIGRAPHS = {k: v for k, v in DIGRAPHS.items() if len(k) == 2}

# Letters a Greeklish typist can plausibly reach for; used to sanity-check output.
LATIN_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def _pick(options: list[tuple[str, int]], rng: random.Random) -> str:
    weights = [w for _, w in options]
    return rng.choices([o for o, _ in options], weights=weights, k=1)[0]


def transliterate(word: str, rng: random.Random) -> str:
    """Render one Greek word as one Greeklish spelling (accent information dropped)."""
    lower = word.lower()
    pieces: list[str] = []
    i = 0
    while i < len(lower):
        pair = lower[i : i + 2]
        if pair in _DIGRAPHS:
            pieces.append(_pick(_DIGRAPHS[pair], rng))
            i += 2
            continue
        ch = lower[i]
        options = _SINGLES.get(ch)
        if options is None:
            # Not a Greek letter (digits, punctuation): pass through untouched.
            pieces.append(ch)
        else:
            pieces.append(_pick(options, rng))
        i += 1
    return "".join(pieces)


def _add_typo(text: str, rng: random.Random) -> str:
    """Simulate fast-typing noise: doubled keys, dropped keys, swapped keys."""
    if len(text) < 7:
        return text
    roll = rng.random()
    pos = rng.randrange(1, len(text) - 1)
    if roll < 0.030 and text[pos] not in "aeiouy":
        return text[:pos] + text[pos] + text[pos:]
    if roll < 0.050:
        return text[:pos] + text[pos + 1 :]
    if roll < 0.065:
        return text[:pos] + text[pos + 1] + text[pos] + text[pos + 2 :]
    return text


def greeklish(word: str, rng: random.Random | None = None, typos: bool = True) -> str:
    """One Greeklish spelling of ``word``, capitalisation preserved."""
    rng = rng or random
    capitalised = word[:1].isupper()
    text = transliterate(word, rng)
    if typos:
        text = _add_typo(text, rng)
    if capitalised and text:
        text = text[:1].upper() + text[1:]
    return text


def variants(word: str, n: int, rng: random.Random | None = None, typos: bool = True) -> list[str]:
    """``n`` distinct-ish Greeklish spellings of ``word``."""
    rng = rng or random
    seen: list[str] = []
    for _ in range(n * 3):
        cand = greeklish(word, rng, typos=typos)
        if cand not in seen:
            seen.append(cand)
        if len(seen) == n:
            break
    return seen


def _iter_chars(word: str) -> Iterable[str]:
    return (c for c in word if c.isalpha())


if __name__ == "__main__":  # quick visual check
    demo = ["καλημέρα", "ευχαριστώ", "παρακαλώ", "τι", "κάνεις", "άνθρωπος", "Περικλής", "σπίτι"]
    rng = random.Random(0)
    for w in demo:
        print(w, variants(w, 5, rng))


# --- alignment -------------------------------------------------------------
# The single-pass model needs to know which Greek character every typed Latin
# character stands for.  We can produce that for free while generating.


def _pieces(lower: str, rng: random.Random):
    """Yield (latin_piece, greek_index, greek_len) for one Greek word."""
    i = 0
    while i < len(lower):
        pair = lower[i : i + 2]
        if pair in _DIGRAPHS:
            yield _pick(_DIGRAPHS[pair], rng), i, 2
            i += 2
            continue
        ch = lower[i]
        options = _SINGLES.get(ch)
        yield (_pick(options, rng) if options else ch), i, 1 if options else 0
        i += 1


def aligned_greeklish(word: str, rng: random.Random, typos: bool = True) -> tuple[str, list[str]]:
    """Greeklish spelling plus, for every Latin character, the Greek it renders.

    A Latin character can stand for 0 Greek characters ('h' in 'ch'), 1, or 2
    (a dropped Greek letter is folded into its neighbour).
    """
    capitalised = word[:1].isupper()
    lower = word.lower()
    text: list[str] = []
    labels: list[str] = []
    for latin, gi, glen in _pieces(lower, rng):
        if not latin:
            continue
        greek = lower[gi : gi + glen]
        p, g = len(latin), len(greek)
        if g == 0:
            positions = [""] * p
        elif p >= g:
            positions = [""] * (p - g) + list(greek)
        else:  # more Greek than Latin: fold the tail onto the last character
            positions = [""] * (p - 1) + [greek]
        text.append(latin)
        labels.extend(positions)

    if typos and len(text) >= 7:
        roll = rng.random()
        pos = rng.randrange(1, len(text) - 1)
        if roll < 0.030 and text[pos] not in "aeiouy":
            text.insert(pos, text[pos])
            labels.insert(pos, "")
        elif roll < 0.050:
            orphan = labels.pop(pos)
            del text[pos]
            labels[pos - 1] += orphan
        # (no transposition here: it would scramble the label order the model learns)

    out = "".join(text)
    if capitalised and out:
        out = out[:1].upper() + out[1:]
        if labels and labels[0]:
            labels[0] = labels[0][:1].upper() + labels[0][1:]
    return out, labels
