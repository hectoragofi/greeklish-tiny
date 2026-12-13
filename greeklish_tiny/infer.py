"""Runtime: convert Greeklish text to accented Greek, word by word.

    python -m greeklish_tiny.infer "kalimera ti kaneis"
    echo "efxaristo poly" | python -m greeklish_tiny.infer -

Two backends share one interface:

  mono   (default, best speed)  one forward pass per word, ~1 ms on CPU
  seq2seq                       higher quality, one decode step per character

Behaviour that matters for a typing assistant:
  * punctuation, digits and whitespace are never touched;
  * a word is only replaced when the model is confident, otherwise the text
    stays exactly as typed (leaving Greeklish beats inventing a wrong word);
  * capitalisation and final sigma come from the model.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

from .vocab import EOS, PAD, SOS, decode_tgt, encode_src

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEQ2SEQ = ROOT / "checkpoints" / "tiny.pt"
DEFAULT_MONO = ROOT / "checkpoints" / "mono.pt"

TOKEN_RE = re.compile(r"[A-Za-z\u00c0-\u024f']+|\d+|\s+|[^\sA-Za-z\d]+")


def is_greeklish(token: str) -> bool:
    return bool(token) and token[0].isalpha() and token.isascii()


class Seq2SeqTranscriber:
    name = "seq2seq"

    def __init__(self, checkpoint: Path, device: str | None = None):
        from .checkpoint import load_checkpoint

        self.model, self.meta = load_checkpoint(checkpoint)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    @torch.no_grad()
    def convert_words(self, words: list[str]) -> list[tuple[str, float]]:
        if not words:
            return []
        out: list[tuple[str, float]] = []
        for start in range(0, len(words), 128):
            chunk = words[start : start + 128]
            ids = [encode_src(w) for w in chunk]
            width = max(len(i) for i in ids)
            src = torch.full((len(ids), width), PAD, dtype=torch.long)
            for j, e in enumerate(ids):
                src[j, : len(e)] = torch.tensor(e)
            src = src.to(self.device)
            src_pad = src.eq(PAD)
            memory = self.model.encode(src, src_pad)
            ys = torch.full((len(chunk), 1), SOS, dtype=torch.long, device=self.device)
            logp = torch.zeros(len(chunk), device=self.device)
            emitted = torch.zeros(len(chunk), device=self.device)
            done = torch.zeros(len(chunk), dtype=torch.bool, device=self.device)
            for _ in range(26):
                step = torch.log_softmax(self.model.decode(memory, src_pad, ys)[:, -1, :].float(), -1)
                nxt = step.argmax(-1)
                tok_logp = step.gather(1, nxt.unsqueeze(1)).squeeze(1)
                live = ~done
                logp += torch.where(live, tok_logp, torch.zeros_like(tok_logp))
                emitted += live.float()
                done |= nxt.eq(EOS)
                ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
                if bool(done.all()):
                    break
            probs = torch.exp(logp / emitted.clamp(min=1)).tolist()
            for row, p in zip(ys[:, 1:].tolist(), probs):
                out.append((decode_tgt(row), p))
        return out


class MonoTranscriber:
    name = "mono"

    def __init__(self, checkpoint: Path, device: str | None = None):
        from .mono import load_mono

        self.model, self.label_vocab = load_mono(checkpoint)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    def convert_words(self, words: list[str]) -> list[tuple[str, float]]:
        return self.convert_context([([], w, []) for w in words])

    def convert_context(self, examples: list[tuple[list[str], str, list[str]]]) -> list[tuple[str, float]]:
        """Neighbouring words are passed in as typed, so τη/τι is decided by the sentence."""
        from .mono import mono_predict_ctx

        if not examples:
            return []
        out: list[tuple[str, float]] = []
        for start in range(0, len(examples), 128):
            out.extend(mono_predict_ctx(self.model, self.label_vocab, examples[start : start + 128], self.device))
        return out


def load_transcriber(checkpoint: str | Path | None = None, backend: str = "auto",
                     device: str | None = None):
    path = Path(checkpoint) if checkpoint else None
    if backend == "auto":
        if path is None:
            path = DEFAULT_MONO if DEFAULT_MONO.exists() else DEFAULT_SEQ2SEQ
        backend = "mono" if "mono" in path.stem else "seq2seq"
    if path is None:
        path = DEFAULT_MONO if backend == "mono" else DEFAULT_SEQ2SEQ
    cls = MonoTranscriber if backend == "mono" else Seq2SeqTranscriber
    return cls(path, device=device)


class Transcriber:
    """Text-level wrapper: tokenises, converts only Greeklish tokens, keeps everything else."""

    def __init__(self, checkpoint: str | Path | None = None, backend: str = "auto",
                 device: str | None = None, threshold: float = 0.55):
        self.backend = load_transcriber(checkpoint, backend, device)
        self.threshold = threshold

    def convert_text(self, text: str, threshold: float | None = None, window: int = 2) -> str:
        limit = self.threshold if threshold is None else threshold
        tokens = TOKEN_RE.findall(text)
        positions = [i for i, t in enumerate(tokens) if is_greeklish(t)]
        words = [tokens[i] for i in positions]
        results = self.convert_context(words, window)
        for i, (pred, prob) in zip(positions, results):
            if pred and prob >= limit:
                tokens[i] = pred
        return "".join(tokens)

    def convert_context(self, words: list[str], window: int = 2) -> list[tuple[str, float]]:
        examples = [
            (words[max(0, k - window) : k], words[k], words[k + 1 : k + 1 + window])
            for k in range(len(words))
        ]
        if hasattr(self.backend, "convert_context"):
            return self.backend.convert_context(examples)
        return self.backend.convert_words(words)

    def convert_word(self, word: str) -> tuple[str, float]:
        return self.backend.convert_words([word])[0]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Greeklish -> accented Greek, offline, word by word")
    ap.add_argument("text", nargs="*", help="text to convert; '-' reads stdin")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--backend", choices=["auto", "mono", "seq2seq"], default="auto")
    ap.add_argument("--device", default=None)
    ap.add_argument("--threshold", type=float, default=0.55, help="below this confidence the word is left as typed")
    ap.add_argument("--show-confidence", action="store_true")
    args = ap.parse_args(argv)

    tr = Transcriber(args.checkpoint, args.backend, args.device, args.threshold)
    text = " ".join(args.text)
    if text in ("-", ""):
        text = sys.stdin.read().rstrip("\n")
    if args.show_confidence:
        for word in TOKEN_RE.findall(text):
            if is_greeklish(word):
                pred, prob = tr.convert_word(word)
                print(f"{word:20s} -> {pred:20s} p={prob:.3f}")
        return
    print(tr.convert_text(text))


if __name__ == "__main__":
    main()
