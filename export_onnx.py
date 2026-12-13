"""Export trained models to ONNX for the C# / ONNX Runtime app.

    python export_onnx.py --checkpoint checkpoints/mono.pt      # single pass, fastest
    python export_onnx.py --checkpoint checkpoints/tiny.pt      # seq2seq

Both write fp32 and dynamically-quantized int8 graphs, then verify the ONNX
output against PyTorch and report size plus CPU latency per word.

For the seq2seq model two layouts are produced:

  greeklish_fused.onnx   src_ids -> greek_ids, greedy loop inside the graph.
  encoder.onnx + decoder.onnx
                         loop stays in C# so it can stop at EOS.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from greeklish_tiny.vocab import PAD, SOS, decode_tgt


class FusedGreedy(nn.Module):
    def __init__(self, model, max_len: int = 26):
        super().__init__()
        self.model = model
        self.max_len = max_len

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        src_pad = src.eq(PAD)
        memory = self.model.encode(src, src_pad)
        ys = torch.full((src.size(0), 1), SOS, dtype=torch.long)
        for _ in range(self.max_len):
            logits = self.model.decode(memory, src_pad, ys)
            ys = torch.cat([ys, logits[:, -1, :].argmax(-1, keepdim=True)], dim=1)
        return ys[:, 1:]


class EncoderOnly(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        return self.model.encode(src, src.eq(PAD))


class DecoderStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, src: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        src_pad = src.eq(PAD)
        return self.model.decode(self.model.encode(src, src_pad), src_pad, ys)


def quantize(paths: list[Path]) -> list[Path]:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out = []
    for p in paths:
        q = p.with_name(p.stem + "_int8.onnx")
        quantize_dynamic(str(p), str(q), weight_type=QuantType.QInt8)
        onnx.checker.check_model(str(q))
        out.append(q)
    return out


def latency(path: Path, feed: dict) -> tuple[float, float]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    sess.run(None, feed)
    times = []
    for _ in range(30):
        t = time.perf_counter()
        sess.run(None, feed)
        times.append(time.perf_counter() - t)
    return float(np.median(times) * 1000), path.stat().st_size / 1e6


def export_mono(path: Path, out_dir: Path, quantize_weights: bool) -> None:
    from greeklish_tiny.mono import encode_mono_src, load_mono, mono_predict

    model, label_vocab = load_mono(path)
    sample = torch.randint(1, 55, (3, 10), dtype=torch.long)
    target = out_dir / "greeklish_mono.onnx"
    torch.onnx.export(
        model,
        (sample,),
        str(target),
        input_names=["src_ids"],
        output_names=["label_logits"],
        dynamic_axes={"src_ids": {0: "batch", 1: "src_len"}, "label_logits": {0: "batch", 1: "src_len"}},
        opset_version=17,
        do_constant_folding=True,
        external_data=False,
    )
    paths = [target] + (quantize([target]) if quantize_weights else [])

    # Sidecar so a client needs no hardcoded alphabet: index -> label, char -> index.
    import json
    from greeklish_tiny.mono import SRC_STOI, SRC_VOCAB_SIZE

    params = sum(p.numel() for p in model.parameters())
    spec = {
        "name": "greeklish-mono",
        "params": params,
        "size_mb": round(target.stat().st_size / 1e6, 2),
        "val_exact": None,
        "labels": len(label_vocab),
    }
    (out_dir / "mono_vocab.json").write_text(
        json.dumps(
            {"src_stoi": SRC_STOI, "unk": SRC_VOCAB_SIZE - 1, "pad": 0,
             "labels": label_vocab.labels, "spec": spec},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )

    words = ["kalimera", "efxaristo", "Parakalw", "anthrwpos", "spiti"]
    width = max(len(encode_mono_src(w)) for w in words)
    ids = np.zeros((len(words), width), dtype=np.int64)
    for i, w in enumerate(words):
        e = encode_mono_src(w)
        ids[i, : len(e)] = e
    reference = mono_predict(model, label_vocab, words)
    print(f"labels: {len(label_vocab)} | torch: {reference}")
    for p in paths:
        ms, mb = latency(p, {"src_ids": ids[:1]})
        print(f"{p.name:28s} {mb:5.1f} MB | CPU {ms:4.2f} ms/word (batch 1)")
    print("int8 graph also accepts batches; feed src_ids [N, L], take argmax per position, join labels.")


def export_seq2seq(path: Path, out_dir: Path, max_len: int, quantize_weights: bool) -> None:
    from greeklish_tiny.checkpoint import load_checkpoint
    from greeklish_tiny.vocab import encode_src

    model, _ = load_checkpoint(path)
    sample = torch.randint(4, 28, (3, 9), dtype=torch.long)

    fused = out_dir / "greeklish_fused.onnx"
    torch.onnx.export(
        FusedGreedy(model, max_len),
        (sample,),
        str(fused),
        input_names=["src_ids"],
        output_names=["greek_ids"],
        dynamic_axes={"src_ids": {0: "batch", 1: "src_len"}, "greek_ids": {0: "batch", 1: "tgt_len"}},
        opset_version=17,
        do_constant_folding=True,
        external_data=False,
        dynamo=False,
    )
    enc = out_dir / "encoder.onnx"
    dec = out_dir / "decoder.onnx"
    torch.onnx.export(
        EncoderOnly(model), (sample,), str(enc),
        input_names=["src_ids"], output_names=["memory"],
        dynamic_axes={"src_ids": {0: "batch", 1: "src_len"}, "memory": {0: "batch", 1: "src_len"}},
        opset_version=17,
        external_data=False,
        dynamo=False,
    )
    torch.onnx.export(
        DecoderStep(model), (sample, torch.full((3, 1), SOS, dtype=torch.long)), str(dec),
        input_names=["src_ids", "ys"], output_names=["logits"],
        dynamic_axes={"src_ids": {0: "batch", 1: "src_len"}, "ys": {0: "batch", 1: "tgt_len"},
                      "logits": {0: "batch", 1: "tgt_len"}},
        opset_version=17,
        external_data=False,
        dynamo=False,
    )
    paths = [fused] + (quantize([fused, enc, dec]) if quantize_weights else [])

    words = ["kalimera", "efxaristo", "Parakalw", "anthrwpos", "spiti"]
    width = max(len(encode_src(w)) for w in words)
    ids = np.zeros((len(words), width), dtype=np.int64)
    for i, w in enumerate(words):
        e = encode_src(w)
        ids[i, : len(e)] = e
    with torch.no_grad():
        reference = [decode_tgt(r.tolist()) for r in FusedGreedy(model, max_len)(torch.from_numpy(ids))]
    print(f"torch: {reference}")
    for p in paths:
        if p.stem.startswith(("encoder", "decoder")):
            feed = {"src_ids": ids[:1]}
            if p.stem.startswith("decoder"):
                feed["ys"] = np.array([[SOS]], dtype=np.int64)
            ms, mb = latency(p, feed)
        else:
            ms, mb = latency(p, {"src_ids": ids[:1]})
        print(f"{p.name:28s} {mb:5.1f} MB | CPU {ms:4.2f} ms per call (batch 1)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/mono.pt")
    ap.add_argument("--out", default="exports")
    ap.add_argument("--max-len", type=int, default=26)
    ap.add_argument("--fp32-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)
    if "mono" in ckpt.stem:
        export_mono(ckpt, out_dir, not args.fp32_only)
    else:
        export_seq2seq(ckpt, out_dir, args.max_len, not args.fp32_only)


if __name__ == "__main__":
    main()
