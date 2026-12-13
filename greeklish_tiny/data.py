"""Lexicon loading and on-the-fly training-pair generation."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import phonology
from .vocab import encode_src, encode_tgt, is_greek_word, PAD

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DICT_PATH = DATA_DIR / "el_GR.dic"
SENT_PATH = DATA_DIR / "ell.tsv.bz2"
ZIPF_CACHE = DATA_DIR / "zipf_el.json"

MIN_LEN, MAX_LEN = 1, 24


def load_lexicon(path: Path = DICT_PATH, limit: int | None = None) -> list[str]:
    """Read the LibreOffice el_GR hunspell dictionary (cp1253, one word per line)."""
    raw = path.read_bytes().decode("cp1253", errors="ignore")
    words: set[str] = set()
    for line in raw.splitlines()[1:]:  # first line is the entry count
        w = line.replace("¶", "").strip()
        if not w or "/" in w:
            continue
        if not (MIN_LEN <= len(w) <= MAX_LEN):
            continue
        if not is_greek_word(w):
            continue
        words.add(w)
    out = sorted(words)
    if limit:
        out = out[:limit]
    return out


def split_words(words: list[str], val_mod: int = 40, val_rem: int = 7) -> tuple[list[str], list[str]]:
    """Hold out whole words (not spellings) so validation measures unseen words."""
    train, val = [], []
    for w in words:
        (val if hash_word(w) % val_mod == val_rem else train).append(w)
    return train, val


def hash_word(word: str) -> int:
    """Stable across runs (Python's hash() is salted)."""
    h = 2166136261
    for ch in word:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h


def word_frequencies(words: list[str]) -> np.ndarray:
    """Zipf frequency per word, cached; 0.0 means 'no evidence, treat as rare'."""
    if ZIPF_CACHE.exists():
        cached = json.loads(ZIPF_CACHE.read_text(encoding="utf-8"))
        if len(cached) == len(words):
            return np.asarray(cached, dtype=np.float64)
    try:
        from wordfreq import zipf_frequency

        freqs = [zipf_frequency(w, "el") for w in words]
        ZIPF_CACHE.write_text(json.dumps([round(f, 2) for f in freqs]), encoding="utf-8")
        return np.asarray(freqs, dtype=np.float64)
    except Exception:  # wordfreq missing -> uniform
        return np.zeros(len(words), dtype=np.float64)


def sampling_weights(freqs: np.ndarray) -> np.ndarray:
    """Mild preference for words people actually type, without starving rare forms."""
    boosted = 0.35 + np.clip(freqs - 2.0, 0.0, None) ** 2 / 8.0
    return boosted / boosted.sum()


class WordSampler:
    """Weighted sampler with a uniform floor, so rare inflections still get seen."""

    def __init__(self, words: list[str], weights: np.ndarray, uniform_share: float = 0.30):
        self.words = words
        self.uniform_share = uniform_share
        self.cdf = np.cumsum(weights)
        self.cdf /= self.cdf[-1]

    def sample(self, n: int, rng: np.random.Generator) -> list[str]:
        n_uni = int(n * self.uniform_share)
        picks = rng.integers(0, len(self.words), size=n_uni)
        idx = np.searchsorted(self.cdf, rng.random(n - n_uni), side="right")
        idx = np.clip(idx, 0, len(self.words) - 1)
        return [self.words[i] for i in picks] + [self.words[i] for i in idx]


def make_batch(
    greek_words: list[str],
    rng: random.Random,
    typos: bool = True,
    max_src: int = 40,
    max_tgt: int = 26,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn target Greek words into (greeklish input ids, shifted target ids)."""
    src_rows, tgt_rows = [], []
    for word in greek_words:
        g = phonology.greeklish(word, rng, typos=typos)
        s = encode_src(g)[:max_src]
        t = encode_tgt(word)[:max_tgt]
        src_rows.append(s)
        tgt_rows.append(t)
    src = np.zeros((len(src_rows), max(len(r) for r in src_rows)), dtype=np.int64)
    tgt = np.zeros((len(tgt_rows), max(len(r) for r in tgt_rows)), dtype=np.int64)
    for i, r in enumerate(src_rows):
        src[i, : len(r)] = r
    for i, r in enumerate(tgt_rows):
        tgt[i, : len(r)] = r
    return src, tgt


def load_sentences(path: Path = SENT_PATH, min_len: int = 3, max_len: int = 30) -> list[list[str]]:
    """Greek sentences from the Tatoeba export (id 	 lang 	 text).

    Context training needs real word order, not a word list. Sentences are kept as
    lowercase Greek word tokens; punctuation is dropped because the model never
    sees it.
    """
    import bz2

    raw = bz2.decompress(path.read_bytes()).decode("utf-8", "ignore")
    out: list[list[str]] = []
    for line in raw.splitlines():
        parts = line.split("	")
        if len(parts) < 3:
            continue
        tokens = []
        for tok in parts[2].split():
            tok = tok.strip(".,;:!?«»\"'()[]-·").lower()
            if tok and is_greek_word(tok):
                tokens.append(tok)
        if min_len <= len(tokens) <= max_len:
            out.append(tokens)
    return out


class ContextSampler:
    """Training examples: a Greek word plus the words around it.

    ``right_drop`` simulates live typing, where the following word has not been
    typed yet; ``context_prob`` keeps some context-free examples so a single word
    still converts correctly on its own.
    """

    def __init__(
        self,
        sentences: list[list[str]],
        word_sampler: WordSampler,
        context_prob: float = 0.75,
        right_drop: float = 0.45,
        window: int = 2,
    ):
        self.sentences = sentences
        self.word_sampler = word_sampler
        self.context_prob = context_prob
        self.right_drop = right_drop
        self.window = window

    def sample(self, n: int, rng: np.random.Generator, py_rng: random.Random) -> list[tuple[list[str], str, list[str]]]:
        n_ctx = int(n * self.context_prob)
        out: list[tuple[list[str], str, list[str]]] = []
        for _ in range(n_ctx):
            sent = self.sentences[py_rng.randrange(len(self.sentences))]
            i = py_rng.randrange(len(sent))
            left = sent[max(0, i - self.window) : i]
            right = [] if py_rng.random() < self.right_drop else sent[i + 1 : i + 1 + self.window]
            out.append((left, sent[i], right))
        for w in self.word_sampler.sample(n - n_ctx, rng):
            out.append(([], w, []))
        py_rng.shuffle(out)
        return out
