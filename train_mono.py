"""Train the single-pass model (one forward pass per word).

Word-only (the original):
    python train_mono.py --epochs 10 --steps-per-epoch 3000 --batch 512

Context-conditioned (the default now — neighbours on both sides, so τη/τι and
στης/στις are decided by the sentence):
    python train_mono.py --context --epochs 6 --steps-per-epoch 4000 --batch 512
"""

from __future__ import annotations

import argparse
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from greeklish_tiny import phonology
from greeklish_tiny.data import (
    ContextSampler,
    WordSampler,
    load_lexicon,
    load_sentences,
    sampling_weights,
    split_words,
    word_frequencies,
)
from greeklish_tiny.mono import (
    LabelVocab,
    MonoModel,
    make_ctx_batch,
    make_mono_batch,
    mono_predict,
    mono_predict_ctx,
    save_mono,
)
from greeklish_tiny.vocab import strip_accents

WINDOW = 2


def build_val_pairs(val_words: list[str], n: int, seed: int = 1234, typos: bool = False):
    rng = random.Random(seed)
    words = rng.sample(val_words, min(n, len(val_words)))
    return [(phonology.greeklish(w, rng, typos=typos), w) for w in words]


def build_val_contexts(sentences: list[list[str]], n: int, seed: int, with_right: bool):
    """(left, target as typed, right, expected) from held-out sentences."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        sent = sentences[rng.randrange(len(sentences))]
        i = rng.randrange(len(sent))
        left = [phonology.greeklish(w, rng, typos=False) for w in sent[max(0, i - WINDOW) : i]]
        right = [] if not with_right else [
            phonology.greeklish(w, rng, typos=False) for w in sent[i + 1 : i + 1 + WINDOW]
        ]
        out.append((left, phonology.greeklish(sent[i], rng, typos=False), right, sent[i]))
    return out


@torch.no_grad()
def evaluate(model, label_vocab, pairs, device, batch: int = 512):
    model.eval()
    exact = loose = 0
    for i in range(0, len(pairs), batch):
        chunk = pairs[i : i + batch]
        preds = mono_predict(model, label_vocab, [s for s, _ in chunk], device)
        for (_, target), pred in zip(chunk, preds):
            exact += pred == target
            loose += strip_accents(pred) == strip_accents(target)
    model.train()
    return exact / len(pairs), loose / len(pairs)


@torch.no_grad()
def evaluate_ctx(model, label_vocab, contexts, device, batch: int = 256):
    model.eval()
    exact = loose = 0
    for i in range(0, len(contexts), batch):
        chunk = contexts[i : i + batch]
        preds = mono_predict_ctx(
            model, label_vocab, [(l, t, r) for l, t, r, _ in chunk], device
        )
        for (_, _, _, target), (pred, _) in zip(chunk, preds):
            exact += pred == target
            loose += strip_accents(pred) == strip_accents(target)
    model.train()
    return exact / len(contexts), loose / len(contexts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--steps-per-epoch", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--val-words", type=int, default=2500)
    ap.add_argument("--val-sentences", type=int, default=1200)
    ap.add_argument("--context", action="store_true", help="condition on neighbouring words")
    ap.add_argument("--context-prob", type=float, default=0.75)
    ap.add_argument("--right-drop", type=float, default=0.45,
                    help="fraction of examples with no right context, i.e. typed live")
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--conv-layers", type=int, default=2)
    ap.add_argument("--ffn", type=int, default=384)
    ap.add_argument("--out", default="checkpoints/mono.pt")
    ap.add_argument("--resume", default=None, help="continue training from this checkpoint")
    ap.add_argument("--seed", type=int, default=0)
    arg = ap.parse_args()

    torch.manual_seed(arg.seed)
    random.seed(arg.seed)
    np.random.seed(arg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    words = load_lexicon()
    train_words, val_words = split_words(words)
    print(f"lexicon {len(words)} | train {len(train_words)} | val {len(val_words)}", flush=True)

    if arg.resume:
        from greeklish_tiny.mono import load_mono

        model, label_vocab = load_mono(arg.resume)
        print(f"resumed from {arg.resume}", flush=True)
    else:
        label_vocab = LabelVocab.build(words, min_count=2)
        model = MonoModel(len(label_vocab))
    cfg = dict(
        d_model=arg.d_model, layers=arg.layers, ffn=arg.ffn, conv_layers=arg.conv_layers
    )
    print(f"label vocab: {len(label_vocab)}", flush=True)

    freqs = word_frequencies(words)
    freq_by_word = dict(zip(words, freqs))
    pool = list(train_words)
    pool_weights = sampling_weights(np.asarray([freq_by_word[w] for w in pool]))

    ctx_sampler = None
    val_ctx = val_live = None
    if arg.context:
        sentences = load_sentences()
        # The inflection dictionary has no clitics at all (στις, της, δεν, θα are
        # absent), so without this the model only ever met them as context and
        # invented accented spellings. Add the sentence vocabulary as targets, and
        # weight function words up: they carry the ambiguity.
        from collections import Counter

        counts = Counter(tok for sent in sentences for tok in sent)
        extra = [w for w in counts if w not in freq_by_word]
        extra_w = np.asarray([counts[w] for w in extra], dtype=float) ** 0.5
        extra_w = extra_w / extra_w.sum() * 0.65
        pool = pool + extra
        pool_weights = np.concatenate([pool_weights * 0.35, extra_w])
        pool_weights = pool_weights / pool_weights.sum()
        print(f"word pool: {len(pool)} ({len(extra)} from sentences)", flush=True)
        train_sents = [s for i, s in enumerate(sentences) if i % 10 != 3]
        val_sents = [s for i, s in enumerate(sentences) if i % 10 == 3]
        ctx_sampler = ContextSampler(
            train_sents, None, context_prob=arg.context_prob, right_drop=arg.right_drop
        )
        val_ctx = build_val_contexts(val_sents, arg.val_sentences, seed=5, with_right=True)
        val_live = build_val_contexts(val_sents, arg.val_sentences, seed=6, with_right=False)
        print(
            f"sentences: train {len(train_sents)} | val {len(val_sents)} | "
            f"context prob {arg.context_prob} | right dropped {arg.right_drop:.0%}",
            flush=True,
        )

    sampler = WordSampler(pool, pool_weights)
    if ctx_sampler is None:
        pass
    else:
        ctx_sampler.word_sampler = sampler

    val_pairs = build_val_pairs(val_words, arg.val_words)
    val_pairs_typos = build_val_pairs(val_words, arg.val_words, seed=99, typos=True)

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params/1e6:.2f}M params | device {device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=arg.lr, weight_decay=0.01)
    total = arg.epochs * arg.steps_per_epoch

    def lr_at(step: int) -> float:
        if step < arg.warmup:
            return arg.lr * (step + 1) / arg.warmup
        p = (step - arg.warmup) / max(1, total - arg.warmup)
        return 0.5 * arg.lr * (1 + math.cos(math.pi * min(1.0, p)))

    rng = random.Random(arg.seed + 1)
    np_rng = np.random.default_rng(arg.seed + 2)
    best = 0.0
    step = 0
    t0 = time.time()
    running = 0.0
    last_log = time.time()

    for epoch in range(1, arg.epochs + 1):
        for _ in range(arg.steps_per_epoch):
            if ctx_sampler is not None:
                examples = ctx_sampler.sample(arg.batch, np_rng, rng)
                src, lab = make_ctx_batch(examples, label_vocab, rng)
            else:
                src, lab = make_mono_batch(sampler.sample(arg.batch, np_rng), label_vocab, rng)
            src_t = torch.from_numpy(src).to(device, non_blocking=True)
            lab_t = torch.from_numpy(lab).to(device, non_blocking=True)
            if ctx_sampler is None:  # word-only mode supervises padding with the empty label
                lab_t = torch.where(src_t.eq(0), torch.full_like(lab_t, -100), lab_t)

            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(src_t)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    lab_t.reshape(-1),
                    ignore_index=-100,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            running += loss.item()
            step += 1
            if step % 100 == 0:
                print(
                    f"ep {epoch} step {step} ({step*100//total}%) loss {running/100:.4f} lr {lr:.2e} "
                    f"{100/max(1e-9, time.time()-last_log):.0f} steps/s",
                    flush=True,
                )
                running = 0.0
                last_log = time.time()
            if step % arg.eval_every == 0 or step == total:
                exact, loose = evaluate(model, label_vocab, val_pairs, device)
                exact_typo, _ = evaluate(model, label_vocab, val_pairs_typos, device)
                if val_ctx is not None:
                    ctx_exact, ctx_loose = evaluate_ctx(model, label_vocab, val_ctx, device)
                    live_exact, _ = evaluate_ctx(model, label_vocab, val_live, device)
                    score = ctx_exact
                    extra = (
                        f" | by sentence {ctx_exact:.2%} (letters {ctx_loose:.2%})"
                        f" | live typing {live_exact:.2%}"
                    )
                else:
                    score = exact
                    extra = ""
                flag = ""
                if score > best:
                    best = score
                    save_mono(model, label_vocab, arg.out, cfg)
                    flag = " *saved"
                print(
                    f"  [eval] step {step} word-alone {exact:.2%} (letters {loose:.2%})"
                    f" | typos {exact_typo:.2%}{extra} | best {best:.2%}{flag}",
                    flush=True,
                )

    print(f"done {(time.time()-t0)/60:.1f} min | best {best:.2%} -> {arg.out}", flush=True)


if __name__ == "__main__":
    main()
