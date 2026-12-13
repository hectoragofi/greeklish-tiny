"""Single-pass (non-autoregressive) Greeklish -> Greek model.

The seq2seq model has to run its decoder once per output character.  This model
instead labels every typed character with the 0-2 Greek characters it stands
for, so one forward pass converts the whole word: no decoding loop, no beam, no
KV cache.  That is what makes it cheap enough to run on every word boundary.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from . import phonology

PAD_IDX = 0
SRC_CHARS = (
    list("abcdefghijklmnopqrstuvwxyz")
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + ["'", "^"]
    + ["|", "<", ">"]          # | between context words, < > wrap the target word
)
SRC_STOI = {c: i + 1 for i, c in enumerate(SRC_CHARS)}
SRC_VOCAB_SIZE = len(SRC_CHARS) + 2  # + pad, + unk
MAX_SRC = 64


def encode_mono_src(spelling: str) -> list[int]:
    return [SRC_STOI.get(c, SRC_VOCAB_SIZE - 1) for c in spelling[:MAX_SRC]]


def encode_ctx(left: list[str], target: str, right: list[str]) -> tuple[list[int], int, int]:
    """Context on both sides of the word to convert.

    ``για | <την> | βοήθεια`` — the frame marks exactly which characters the model
    is asked to label, so context characters never contribute to the loss. Left
    context is dropped first when the window overflows, because it is the cheapest.
    """
    ids: list[int] = []
    for word in left:
        ids.extend(encode_mono_src(word))
        ids.append(SRC_STOI["|"])
    ids.append(SRC_STOI["<"])
    start = len(ids)
    ids.extend(encode_mono_src(target))
    end = len(ids)
    ids.append(SRC_STOI[">"])
    for word in right:
        ids.append(SRC_STOI["|"])
        ids.extend(encode_mono_src(word))

    while len(ids) > MAX_SRC and start > 0:
        del ids[0]
        start -= 1
        end -= 1
    if len(ids) > MAX_SRC:
        cut = len(ids) - MAX_SRC
        ids = ids[:MAX_SRC]
        end = min(end, len(ids))
        start = min(start, end)
    return ids, start, end


@dataclass
class LabelVocab:
    labels: list[str]  # index 0 is EMPTY

    @classmethod
    def build(cls, words: list[str], min_count: int = 20, samples: int = 2, max_labels: int = 600) -> "LabelVocab":
        """Collect the label alphabet, including the folded labels typos produce."""
        from collections import Counter

        rng = random.Random(5)
        cnt: Counter[str] = Counter()
        for w in words:
            for _ in range(samples):
                _, labels = phonology.aligned_greeklish(w, rng, typos=True)
                cnt.update(labels)
        ordered = [lab for lab, c in cnt.most_common() if c >= min_count and 1 <= len(lab) <= 3]
        return cls(["", *ordered[:max_labels]])

    def __len__(self) -> int:
        return len(self.labels)

    def index(self) -> dict[str, int]:
        if getattr(self, "_index", None) is None:
            self._index = {lab: i for i, lab in enumerate(self.labels)}
        return self._index

    def to_ids(self, labels: list[str]) -> list[int]:
        index = self.index()
        return [index.get(lab, 0) for lab in labels]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.labels[i] if 0 <= i < len(self.labels) else "?" for i in ids)


class MonoModel(nn.Module):
    """char CNN (local phonology) + tiny transformer (word-level decisions) + per-char head."""

    def __init__(
        self,
        n_labels: int,
        d_model: int = 192,
        nhead: int = 4,
        layers: int = 2,
        ffn: int = 384,
        conv_layers: int = 2,
        kernel: int = 5,
        dropout: float = 0.1,
        max_len: int = MAX_SRC,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(SRC_VOCAB_SIZE, d_model, padding_idx=PAD_IDX)
        self.pos = nn.Embedding(max_len, d_model)
        self.convs = nn.ModuleList(
            nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2) for _ in range(conv_layers)
        )
        self.conv_norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(conv_layers))
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, ffn, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_labels)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # Padding must never influence a real position: the conv stack reads
        # neighbours, so pad rows are re-zeroed after every stage. Without this a
        # word's output depends on what else is in the batch (single-word
        # inference disagreed with batched inference by 18 points).
        pad_mask = src.eq(PAD_IDX)
        keep = (~pad_mask).unsqueeze(-1).float()
        pos = torch.arange(src.size(1), device=src.device).unsqueeze(0)
        h = (self.emb(src) + self.pos(pos)) * keep
        for conv, norm in zip(self.convs, self.conv_norms):
            y = torch.nn.functional.gelu(conv(h.transpose(1, 2))).transpose(1, 2)
            h = norm(h + y) * keep
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        return self.head(self.norm(h))


def make_mono_batch(
    greek_words: list[str],
    label_vocab: LabelVocab,
    rng: random.Random,
    typos: bool = True,
    cap_prob: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    src_rows: list[list[int]] = []
    lab_rows: list[list[int]] = []
    for word in greek_words:
        target = word
        if word[:1].islower() and rng.random() < cap_prob:
            target = word[:1].upper() + word[1:]
        spelling, labels = phonology.aligned_greeklish(target, rng, typos=typos)
        src_rows.append(encode_mono_src(spelling))
        lab_rows.append(label_vocab.to_ids(labels))
    src = np.zeros((len(src_rows), max(len(r) for r in src_rows)), dtype=np.int64)
    lab = np.zeros((len(lab_rows), src.shape[1]), dtype=np.int64)
    for i, (s, l) in enumerate(zip(src_rows, lab_rows)):
        src[i, : len(s)] = s
        lab[i, : min(len(l), src.shape[1])] = l[: src.shape[1]]
    return src, lab


@torch.no_grad()
def mono_predict(
    model: MonoModel,
    label_vocab: LabelVocab,
    spellings: list[str],
    device: str = "cpu",
    accent_bonus: float = 1.0,
) -> list[str]:
    """Convert words with no context (they still carry the < > frame the model expects)."""
    return [
        text
        for text, _ in mono_predict_ctx(
            model, label_vocab, [([], w, []) for w in spellings], device, accent_bonus
        )
    ]


@torch.no_grad()
def mono_predict_with_conf(
    model: MonoModel,
    label_vocab: LabelVocab,
    spellings: list[str],
    device: str = "cpu",
    accent_bonus: float = 1.0,
) -> list[tuple[str, float]]:
    """Same decode, but keep the confidence so a caller can refuse weak words."""
    return mono_predict_ctx(
        model, label_vocab, [([], w, []) for w in spellings], device, accent_bonus
    )


def save_mono(model: MonoModel, label_vocab: LabelVocab, path, cfg: dict | None = None) -> None:
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "labels": label_vocab.labels, "cfg": cfg or {}},
        path,
    )


def load_mono(path) -> tuple[MonoModel, LabelVocab]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    label_vocab = LabelVocab(payload["labels"])
    model = MonoModel(len(label_vocab), **payload.get("cfg", {}))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, label_vocab


ACCENT_CHARS = set("άέήίόύώΆΈΉΊΌΎΏ")


def _accent_count(label: str) -> int:
    return sum(1 for ch in label if ch in ACCENT_CHARS)


def decode_constrained(
    log_probs: torch.Tensor, label_vocab: "LabelVocab", accent_bonus: float = 0.0
) -> tuple[str, float]:
    """Viterbi over labels with two hard facts of Greek orthography.

    * a word carries at most one tonos, so at most one chosen label may contain
      an accent (labels with two accents are excluded outright);
    * ς only ever appears word-finally, so an accidental final σ becomes ς.

    ``accent_bonus`` nudges the decode toward using an accent at all: the plain
    argmax under-accents because most characters are unaccented.
    """
    n_labels = log_probs.size(-1)
    counts = [ _accent_count(lab) for lab in label_vocab.labels ]
    counts = counts + [0] * (n_labels - len(counts))
    accented = torch.tensor(counts, device=log_probs.device)
    length = log_probs.size(0)
    NEG = -1e9
    dp = torch.tensor([0.0, NEG], device=log_probs.device)
    back_label = torch.zeros(length, 2, dtype=torch.long, device=log_probs.device)
    back_prev = torch.zeros(length, 2, dtype=torch.long, device=log_probs.device)

    for i in range(length):
        row = log_probs[i]
        no_acc = torch.where(accented.eq(0), row, torch.full_like(row, NEG))
        one_acc = torch.where(accented.eq(1), row, torch.full_like(row, NEG))

        stay0, lab0 = (dp[0] + no_acc).max(0)                 # 0 -> 0
        move, lab_move = (dp[0] + one_acc).max(0)             # 0 -> 1
        keep, lab_keep = (dp[1] + no_acc).max(0)              # 1 -> 1
        take = move > keep
        dp1 = torch.where(take, move, keep)
        back_label[i, 1] = torch.where(take, lab_move, lab_keep)
        back_prev[i, 1] = 0 if bool(take) else 1
        dp0 = stay0
        back_label[i, 0] = lab0
        back_prev[i, 0] = 0
        dp = torch.stack([dp0, dp1])

    state = int((dp + torch.tensor([0.0, accent_bonus], device=log_probs.device)).argmax())
    out = []
    logp = 0.0
    for i in range(length - 1, -1, -1):
        lab = int(back_label[i, state])
        logp += float(log_probs[i, lab])
        out.append(label_vocab.labels[lab] if 0 <= lab < len(label_vocab.labels) else "")
        state = int(back_prev[i, state])
    text = "".join(reversed(out))
    if text.endswith("σ"):
        text = text[:-1] + "ς"
    return text, math.exp(logp / max(1, length))


def make_ctx_batch(
    examples: list[tuple[list[str], str, list[str]]],
    label_vocab: LabelVocab,
    rng: random.Random,
    typos: bool = True,
    cap_prob: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """(left, target, right) Greek words -> source ids and labels for the target only.

    Context words are rendered as Greeklish exactly like the target, because at
    inference time they arrive as whatever the typist actually typed.
    """
    index = label_vocab.index()
    src_rows: list[list[int]] = []
    lab_rows: list[list[int]] = []
    for left, target, right in examples:
        word = target
        if word[:1].islower() and rng.random() < cap_prob:
            word = word[:1].upper() + word[1:]
        spelling, labels = phonology.aligned_greeklish(word, rng, typos=typos)
        ids, start, end = encode_ctx(
            [phonology.greeklish(w, rng, typos=False) for w in left],
            spelling,
            [phonology.greeklish(w, rng, typos=False) for w in right],
        )
        lab = [-100] * len(ids)
        for k in range(start, min(end, start + len(labels))):
            lab[k] = index.get(labels[k - start], 0)
        src_rows.append(ids)
        lab_rows.append(lab)
    src = np.zeros((len(src_rows), max(len(r) for r in src_rows)), dtype=np.int64)
    lab = np.full((len(lab_rows), src.shape[1]), -100, dtype=np.int64)
    for i, (s, l) in enumerate(zip(src_rows, lab_rows)):
        src[i, : len(s)] = s
        lab[i, : len(l)] = l
    return src, lab


@torch.no_grad()
def mono_predict_ctx(
    model: MonoModel,
    label_vocab: LabelVocab,
    examples: list[tuple[list[str], str, list[str]]],
    device: str = "cpu",
    accent_bonus: float = 1.0,
) -> list[tuple[str, float]]:
    """Convert each target word given typed Greeklish context on either side."""
    if not examples:
        return []
    out: list[tuple[str, float]] = []
    for base in range(0, len(examples), 128):
        chunk = examples[base : base + 128]
        encoded = [encode_ctx(left, target, right) for left, target, right in chunk]
        width = max(len(ids) for ids, _, _ in encoded)
        src = np.zeros((len(chunk), width), dtype=np.int64)
        for i, (ids, _, _) in enumerate(encoded):
            src[i, : len(ids)] = ids
        logits = model(torch.from_numpy(src).to(device))
        for i, (ids, start, end) in enumerate(encoded):
            rows = torch.log_softmax(logits[i, start:end].float(), dim=-1)
            out.append(decode_constrained(rows.cpu(), label_vocab, accent_bonus))
    return out

