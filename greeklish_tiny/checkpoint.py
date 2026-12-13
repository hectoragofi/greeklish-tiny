"""Saving / loading the tiny model."""

from __future__ import annotations

from pathlib import Path

import torch

from .model import TinySeq2Seq
from .vocab import SRC_VOCAB_SIZE, TGT_VOCAB_SIZE

DEFAULT_CFG = dict(
    d_model=256,
    nhead=4,
    enc_layers=3,
    dec_layers=3,
    ffn=512,
    dropout=0.1,
)


def build_model(cfg: dict | None = None) -> TinySeq2Seq:
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    return TinySeq2Seq(
        SRC_VOCAB_SIZE,
        TGT_VOCAB_SIZE,
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        enc_layers=cfg["enc_layers"],
        dec_layers=cfg["dec_layers"],
        ffn=cfg["ffn"],
        dropout=cfg["dropout"],
    )


def save_checkpoint(model: TinySeq2Seq, path: str | Path, cfg: dict | None = None, extra: dict | None = None) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "cfg": {**DEFAULT_CFG, **(cfg or {})},
        "extra": extra or {},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path) -> tuple[TinySeq2Seq, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(payload.get("cfg"))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("extra", {})
