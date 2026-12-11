"""Transformer encoder-decoder (Vaswani et al. 2017), written from scratch.

Pre-norm residual blocks (as in the Annotated Transformer the 2020 code was based on)
with a final LayerNorm in the encoder and decoder. Masks are boolean tensors where
True means "may attend".
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8000
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    n_layers: int = 6
    dropout: float = 0.1
    pad_id: int = 0
    max_len: int = 512
    tie_embeddings: bool = True   # share src emb, tgt emb and output projection (joint vocab)

    def to_dict(self):
        return asdict(self)


def subsequent_mask(size, device=None):
    """(1, size, size) boolean, True on and below the diagonal."""
    return torch.tril(torch.ones(1, size, size, dtype=torch.bool, device=device))


def make_pad_mask(x, pad_id):
    """(B, 1, T) True where x is a real token."""
    return (x != pad_id).unsqueeze(1)


def make_tgt_mask(tgt, pad_id):
    """(B, T, T): real-token mask AND causal mask."""
    return make_pad_mask(tgt, pad_id) & subsequent_mask(tgt.size(1), tgt.device)


def attention(q, k, v, mask=None, dropout=None):
    """Scaled dot-product attention. q,k,v: (B, H, T, d_k); mask broadcastable to (B, H, Tq, Tk)."""
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    p = F.softmax(scores, dim=-1)
    if dropout is not None:
        p = dropout(p)  # nn.Dropout: respects model.eval() (the 2020 code used F.dropout and never switched it off)
    return torch.matmul(p, v), p


class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads, d_model, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d_k = n_heads, d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        B = query.size(0)
        if mask is not None:
            mask = mask.unsqueeze(1)  # broadcast over heads
        split = lambda x: x.view(B, -1, self.h, self.d_k).transpose(1, 2)
        q, k, v = split(self.q_proj(query)), split(self.k_proj(key)), split(self.v_proj(value))
        x, _ = attention(q, k, v, mask, self.drop)
        x = x.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        return self.o_proj(x)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.w1, self.w2, self.drop = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model), nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.drop(F.relu(self.w1(x))))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=512):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return self.drop(x + self.pe[:, : x.size(1)])


class EncoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = MultiHeadAttention(cfg.n_heads, cfg.d_model, cfg.dropout)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.n1, self.n2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, mask):
        h = self.n1(x)
        x = x + self.drop(self.attn(h, h, h, mask))
        return x + self.drop(self.ff(self.n2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.n_heads, cfg.d_model, cfg.dropout)
        self.src_attn = MultiHeadAttention(cfg.n_heads, cfg.d_model, cfg.dropout)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.n1, self.n2, self.n3 = (nn.LayerNorm(cfg.d_model) for _ in range(3))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        h = self.n1(x)
        x = x + self.drop(self.self_attn(h, h, h, tgt_mask))
        x = x + self.drop(self.src_attn(self.n2(x), memory, memory, src_mask))
        return x + self.drop(self.ff(self.n3(x)))


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.src_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.tgt_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos = PositionalEncoding(cfg.d_model, cfg.dropout, cfg.max_len)
        self.enc_layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.n_layers))
        self.dec_layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.n_layers))
        self.enc_norm, self.dec_norm = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.generator = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.src_emb.weight, 0, cfg.d_model ** -0.5)
        nn.init.normal_(self.tgt_emb.weight, 0, cfg.d_model ** -0.5)
        if cfg.tie_embeddings:
            self.tgt_emb.weight = self.src_emb.weight
            self.generator.weight = self.tgt_emb.weight
        with torch.no_grad():
            self.src_emb.weight[cfg.pad_id].zero_()
        self.scale = math.sqrt(cfg.d_model)

    def encode(self, src, src_mask):
        x = self.pos(self.src_emb(src) * self.scale)
        for layer in self.enc_layers:
            x = layer(x, src_mask)
        return self.enc_norm(x)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        x = self.pos(self.tgt_emb(tgt) * self.scale)
        for layer in self.dec_layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.dec_norm(x)

    def forward(self, src, tgt_in):
        """Teacher-forced logits (B, T, V). tgt_in = <bos> y_1..y_n (without the final token)."""
        pad = self.cfg.pad_id
        src_mask, tgt_mask = make_pad_mask(src, pad), make_tgt_mask(tgt_in, pad)
        return self.generator(self.decode(self.encode(src, src_mask), src_mask, tgt_in, tgt_mask))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
