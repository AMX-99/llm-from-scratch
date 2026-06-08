"""
model/gpt.py
============
Decoder-only transformer from scratch.

Architecture:
  - Pre-RMSNorm (no post-norm instability)
  - Rotary Position Embeddings (RoPE, θ=10000)
  - Grouped Query Attention (GQA, 12Q / 4KV heads)
  - SwiGLU feed-forward network
  - FlashAttention via torch SDPA (is_causal=True)
  - No bias, no dropout, BF16-compatible
  - Weight-tied input/output embeddings

Parameter count: ~100M
  Token embedding:  32000 × 768  = 24.6M
  12 × TransformerBlock           = 75.4M   (GQA reduces KV params vs MHA)
  Final RMSNorm + tied LM head    = shared
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    n_layers:    int   = 12
    d_model:     int   = 768
    n_heads:     int   = 12       # query heads
    n_kv_heads:  int   = 4        # key/value heads (GQA)
    d_head:      int   = 64
    ffn_hidden:  int   = 2048
    context_len: int   = 2048
    vocab_size:  int   = 32000
    rope_theta:  float = 10000.0


# ── RMSNorm ───────────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    Cheaper than LayerNorm — no mean subtraction, no bias.
    Used in LLaMA, Mistral, and most modern LLMs.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps    = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms  = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


# ── Rotary Position Embeddings ────────────────────────────────────────────────

def precompute_rope_freqs(
    d_head: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> torch.Tensor:
    """
    Precompute RoPE rotation frequencies as complex numbers.
    Returns: (max_seq_len, d_head // 2) complex64 tensor.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2).float() / d_head))
    t     = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)   # e^(i·freq·t)


def apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """
    Apply rotary embeddings to query or key tensor.
    x:         (B, n_heads, T, d_head)
    freqs_cis: (T, d_head // 2)  complex
    """
    B, H, T, D = x.shape
    x_c   = torch.view_as_complex(x.float().reshape(B, H, T, D // 2, 2))
    freqs = freqs_cis[:T].unsqueeze(0).unsqueeze(0)        # (1, 1, T, D/2)
    return torch.view_as_real(x_c * freqs).reshape(B, H, T, D).to(x.dtype)


# ── Grouped Query Attention ───────────────────────────────────────────────────

class GroupedQueryAttention(nn.Module):
    """
    Multi-head attention with Grouped Query Attention (GQA).

    n_kv_heads KV heads are shared across n_heads // n_kv_heads query groups.
    Reduces KV cache memory by n_heads/n_kv_heads × vs standard MHA.
    Used in Mistral, LLaMA-2-70B, Gemma, and most modern large LLMs.

    FlashAttention-2 is used automatically via torch SDPA when available.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_heads % config.n_kv_heads == 0, \
            f"n_heads ({config.n_heads}) must be divisible by n_kv_heads ({config.n_kv_heads})"

        self.n_heads    = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep      = config.n_heads // config.n_kv_heads
        self.d_head     = config.d_head

        self.q_proj = nn.Linear(config.d_model, config.n_heads    * config.d_head, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * config.d_head, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * config.d_head, bias=False)
        self.o_proj = nn.Linear(config.n_heads * config.d_head, config.d_model,    bias=False)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads,    self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        # Apply RoPE to queries and keys
        q = apply_rope(q, freqs_cis)
        k = apply_rope(k, freqs_cis)

        # Expand KV heads to match Q heads (GQA repeat interleave)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # FlashAttention-2 via PyTorch SDPA kernel (causal mask)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, -1))
