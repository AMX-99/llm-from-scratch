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


# ── SwiGLU Feed-Forward Network ───────────────────────────────────────────────

class SwiGLUFFN(nn.Module):
    """
    SwiGLU activation function (Noam Shazeer, 2020).
    FFN(x) = (SiLU(W_gate(x)) ⊙ W_up(x)) W_down

    Gating allows the network to suppress irrelevant activations.
    No bias — matches modern LLM conventions.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.up   = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.down = nn.Linear(config.ffn_hidden, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ── Transformer Block ─────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    Pre-norm transformer block.
    Residual stream: x → RMSNorm → Attn → x, x → RMSNorm → FFN → x
    Pre-norm is more stable than post-norm for deep networks.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn  = GroupedQueryAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.ffn   = SwiGLUFFN(config)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), freqs_cis)
        x = x + self.ffn(self.norm2(x))
        return x


# ── GPT ───────────────────────────────────────────────────────────────────────

class GPT(nn.Module):
    """
    Decoder-only transformer (GPT-style).

    Spec:
      n_layers=12, d_model=768, n_heads=12, n_kv_heads=4 (GQA)
      d_head=64, ffn_hidden=2048 (SwiGLU), context_len=2048
      vocab=32K (Mistral BPE), BF16 AMP, FlashAttention

    Total: ~100M parameters (weight-tied embeddings)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks      = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm_out    = RMSNorm(config.d_model)
        self.lm_head     = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: input embedding and LM head share the same matrix
        self.lm_head.weight = self.token_embed.weight

        # Precompute RoPE frequencies (not a trainable parameter)
        self.register_buffer(
            "freqs_cis",
            precompute_rope_freqs(config.d_head, config.context_len, config.rope_theta),
            persistent=False,
        )

        self.apply(self._init_weights)

        # Scale residual projections by 1/√(2·n_layers) to keep residual variance stable
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets:   Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = input_ids.shape
        assert T <= self.config.context_len, \
            f"Sequence length {T} > context_len {self.config.context_len}"

        x         = self.token_embed(input_ids)
        freqs_cis = self.freqs_cis[:T]

        for block in self.blocks:
            x = block(x, freqs_cis)

        x      = self.norm_out(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss

    def count_parameters(self) -> dict[str, int]:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    @torch.no_grad()
    def generate(
        self,
        input_ids:      torch.Tensor,
        max_new_tokens: int   = 100,
        temperature:    float = 1.0,
        top_k:          int   = 50,
    ) -> torch.Tensor:
        """Autoregressive generation with top-k sampling."""
        for _ in range(max_new_tokens):
            ids_cond = input_ids[:, -self.config.context_len:]
            logits, _ = self(ids_cond)
            logits    = logits[:, -1, :] / temperature
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs   = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_id], dim=1)
        return input_ids
