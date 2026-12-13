"""Train the tiny Greeklish -> Greek model.

    python train.py --epochs 8 --steps-per-epoch 6000 --batch 384
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from greeklish_tiny import phonology
from greeklish_tiny.checkpoint import DEFAULT_CFG, build_model, save_checkpoint
from greeklish_tiny.data import (
    WordSampler,
    load_lexicon,
    make_batch,
    sampling_weights,
    split_words,
    word_frequencies,
)
from greeklish_tiny.model import greedy_decode
from greeklish_tiny.vocab import PAD, decode_tgt, encode_src, strip_accents


def build_val_pairs(val_words: list[str], n: int, seed: int = 1234, typos: bool = False) -> list[tuple[list[int], str]]:
    """Fixed validation pairs: one spelling per held-out word, encoded once."""
    rng = random.Random(seed)
    words = rng.sample(val_words, min(n, len(val_words)))
    return [(encode_src(phonology.greeklish(w, rng, typos=typos)), w) for w in words]


@torch.no_grad()
def evaluate(model, pairs, device, batch: int = 256) -> tuple[float, float]:
    """Returns (exact match, accent-insensitive match) on greeklish->greek pairs."""
    model.eval()
    exact = loose = 0
    for i in range(0, len(pairs), batch):
        chunk = pairs[i : i + batch]
        width = max(len(ids) for ids, _ in chunk)
        src = torch.full((len(chunk), width), PAD, dtype=torch.long)
        for j, (ids, _) in enumerate(chunk):
            src[j, : len(ids)] = torch.tensor(ids)
        out = greedy_decode(model, src.to(device), max_len=26)
        for (_, target), row in zip(chunk, out):
            pred = decode_tgt(row.tolist())
            if pred == target:
                exact += 1
            if strip_accents(pred) == strip_accents(target):
                loose += 1
    model.train()
    return exact / len(pairs), loose / len(pairs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps-per-epoch", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=384)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--val-words", type=int, default=2500)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--out", type=str, default="checkpoints/tiny.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="debug: cap lexicon size")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("loading lexicon...", flush=True)
    words = load_lexicon(limit=args.limit)
    train_words, val_words = split_words(words)
    print(f"lexicon: {len(words)} words | train {len(train_words)} | val {len(val_words)}", flush=True)

    freqs = word_frequencies(words)
    freq_by_word = dict(zip(words, freqs))
    train_freqs = np.asarray([freq_by_word[w] for w in train_words])
    sampler = WordSampler(train_words, sampling_weights(train_freqs))
    print(f"freq coverage: {(freqs > 0).mean():.1%} of words have corpus evidence", flush=True)

    val_pairs = build_val_pairs(val_words, args.val_words)
    val_pairs_typos = build_val_pairs(val_words, args.val_words, seed=99, typos=True)
    model = build_model().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params/1e6:.2f}M params | device {device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    total_steps = args.epochs * args.steps_per_epoch

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, total_steps - args.warmup)
        return 0.5 * args.lr * (1 + math.cos(math.pi * min(1.0, progress)))

    rng = random.Random(args.seed + 1)
    np_rng = np.random.default_rng(args.seed + 2)
    best = 0.0
    step = 0
    t0 = time.time()
    running = 0.0
    tokens = 0

    for epoch in range(1, args.epochs + 1):
        for _ in range(args.steps_per_epoch):
            greek = sampler.sample(args.batch, np_rng)
            src, tgt = make_batch(greek, rng)
            src_t = torch.from_numpy(src).to(device, non_blocking=True)
            tgt_t = torch.from_numpy(tgt).to(device, non_blocking=True)
            tgt_in, tgt_out = tgt_t[:, :-1], tgt_t[:, 1:]
            src_pad = src_t.eq(PAD)

            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(src_t, src_pad, tgt_in)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    tgt_out.reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=args.label_smoothing,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            running += loss.item()
            tokens += int(tgt_out.ne(PAD).sum())
            step += 1

            if step % 100 == 0:
                print(
                    f"ep {epoch} step {step} ({step*100//total_steps}%) loss {running/100:.4f} "
                    f"lr {lr:.2e} tok/s {tokens/(time.time()-t0):.0f}",
                    flush=True,
                )
                running = 0.0

            if step % args.eval_every == 0 or step == total_steps:
                exact, loose = evaluate(model, val_pairs, device)
                exact_typo, _ = evaluate(model, val_pairs_typos, device)
                flag = ""
                if exact > best:
                    best = exact
                    save_checkpoint(model, args.out, extra={"step": step, "val_exact": exact})
                    flag = " *saved"
                print(
                    f"  [eval] step {step} exact {exact:.2%} accent-insensitive {loose:.2%} "
                    f"best {best:.2%} | with-typos {exact_typo:.2%}{flag}",
                    flush=True,
                )

    print(f"done in {(time.time()-t0)/60:.1f} min | best val exact {best:.2%} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
