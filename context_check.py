"""Show what sentence context buys, on sentences with a known right answer.

    python context_check.py

Each word is converted twice: alone (as the old dictionary did) and with the two
neighbours it has in the sentence. Differences are marked.
"""

from __future__ import annotations

import argparse

from greeklish_tiny.infer import TOKEN_RE, Transcriber, is_greeklish

CASES = [
    ("ti kaneis simera", "τι κάνεις σήμερα"),
    ("den ksero ti na kano", "δεν ξέρω τι να κάνω"),
    ("pira ena vivlio gia ti douleia", "πήρα ένα βιβλίο για τη δουλειά"),
    ("tha eimaste ekei stis oktw", "θα είμαστε εκεί στις οκτώ"),
    ("to vivlio tis Marias", "το βιβλίο της Μαρίας"),
    ("pame gia kafe meta ti douleia", "πάμε για καφέ μετά τη δουλειά"),
    ("einai i ora na fygoume", "είναι η ώρα να φύγουμε"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/mono_ctx.pt")
    ap.add_argument("--threshold", type=float, default=0.0)
    args = ap.parse_args()

    tr = Transcriber(args.checkpoint, backend="mono", threshold=args.threshold)
    words_of = lambda text: [t for t in TOKEN_RE.findall(text) if is_greeklish(t)]

    alone_hits = ctx_hits = total = 0
    for typed, expected in CASES:
        words = words_of(typed)
        alone = [p for p, _ in tr.convert_context(words, window=0)]
        withctx = [p for p, _ in tr.convert_context(words, window=2)]
        target = expected.split()

        marks = []
        for i, (a, c) in enumerate(zip(alone, withctx)):
            total += 1
            alone_hits += a == target[i]
            ctx_hits += c == target[i]
            if a != c:
                marks.append(f"{words[i]}: {a} → {c}")

        print(f"\n  {typed}")
        print(f"  expected   {' '.join(target)}")
        print(f"  alone      {' '.join(alone)}")
        print(f"  with ctx   {' '.join(withctx)}")
        if marks:
            print("  changed    " + " | ".join(marks))

    print(f"\nwords correct: alone {alone_hits}/{total} ({alone_hits/total:.0%}) | "
          f"with context {ctx_hits}/{total} ({ctx_hits/total:.0%})")


if __name__ == "__main__":
    main()
