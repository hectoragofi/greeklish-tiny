"""Tiny character-level seq2seq transformer (encoder-decoder, Greeklish -> Greek).

Deliberately small: ~4M parameters, char granularity, max 40 source symbols.
It only ever has to learn spelling correspondences, not meaning.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .vocab import SOS, EOS, PAD


class TinySeq2Seq(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        enc_layers: int = 3,
        dec_layers: int = 3,
        ffn: int = 512,
        dropout: float = 0.1,
        max_len: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.src_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD)
        self.src_pos = nn.Embedding(max_len, d_model)
        self.tgt_pos = nn.Embedding(max_len, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, ffn, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, enc_layers, enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(
            d_model, nhead, ffn, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, dec_layers)
        self.enc_norm = nn.LayerNorm(d_model)
        self.dec_norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, tgt_vocab_size, bias=False)
        # Weight tying: the Greek output embedding doubles as the classifier.
        self.out.weight = self.tgt_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for emb in (self.src_pos, self.tgt_pos):
            nn.init.normal_(emb.weight, std=0.02)

    def encode(self, src: torch.Tensor, src_pad_mask: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(src.size(1), device=src.device).unsqueeze(0)
        h = self.src_emb(src) * math.sqrt(self.d_model) + self.src_pos(pos)
        h = self.encoder(h, src_key_padding_mask=src_pad_mask)
        return self.enc_norm(h)

    def decode(self, memory: torch.Tensor, memory_pad_mask: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(tgt_in.size(1), device=tgt_in.device).unsqueeze(0)
        h = self.tgt_emb(tgt_in) * math.sqrt(self.d_model) + self.tgt_pos(pos)
        tgt_len = tgt_in.size(1)
        causal = torch.triu(
            torch.ones(tgt_len, tgt_len, device=tgt_in.device, dtype=torch.bool), diagonal=1
        )
        h = self.decoder(
            h,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_in.eq(PAD),
            memory_key_padding_mask=memory_pad_mask,
        )
        return self.out(self.dec_norm(h))

    def forward(self, src: torch.Tensor, src_pad_mask: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(src, src_pad_mask), src_pad_mask, tgt_in)


@torch.no_grad()
def greedy_decode(model: TinySeq2Seq, src: torch.Tensor, max_len: int = 24) -> torch.Tensor:
    """Batched greedy decoding. Returns [B, max_len] of target ids (no SOS column)."""
    model.eval()
    src_pad_mask = src.eq(PAD)
    memory = model.encode(src, src_pad_mask)
    bsz = src.size(0)
    ys = torch.full((bsz, 1), SOS, dtype=torch.long, device=src.device)
    finished = torch.zeros(bsz, dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        logits = model.decode(memory, src_pad_mask, ys)
        nxt = logits[:, -1, :].argmax(-1)
        ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
        finished |= nxt.eq(EOS)
        if bool(finished.all()):
            break
    return ys[:, 1:]
