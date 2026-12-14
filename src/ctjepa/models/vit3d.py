"""Variable-length 3-D ViT blocks with partial physical-coordinate RoPE."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ctjepa.models.rope import apply_partial_rope_3d

try:
    from flash_attn import flash_attn_varlen_qkvpacked_func
except ImportError:  # pragma: no cover - available in the training image
    flash_attn_varlen_qkvpacked_func = None


@dataclass(frozen=True)
class EncoderConfig:
    width: int
    depth: int
    heads: int
    mlp_ratio: float = 4.0
    layer_scale: float = 0.1
    drop_path: float = 0.0

    @property
    def head_dim(self) -> int:
        if self.width % self.heads:
            raise ValueError("encoder width must be divisible by heads")
        return self.width // self.heads


MODEL_VARIANTS = {
    "vit_b": EncoderConfig(width=768, depth=12, heads=12),
}


def _apply_rope_heads(values: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    # values: total_tokens, heads, head_dim
    return apply_partial_rope_3d(
        values.permute(1, 0, 2), coordinates.unsqueeze(0)
    ).permute(1, 0, 2)


def _fallback_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Correct CPU/test fallback; production uses FlashAttention varlen."""
    outputs: list[torch.Tensor] = []
    boundaries = [int(value) for value in cu_seqlens.cpu().tolist()]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if stop == start:
            continue
        query = q[start:stop].transpose(0, 1)[None]
        key = k[start:stop].transpose(0, 1)[None]
        value = v[start:stop].transpose(0, 1)[None]
        attended = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=False
        )
        outputs.append(attended[0].transpose(0, 1))
    if not outputs:
        return q.new_empty((0, q.shape[1], q.shape[2]))
    return torch.cat(outputs)


class VarlenAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=True)
        self.proj = nn.Linear(width, width)

    def forward(
        self,
        tokens: torch.Tensor,
        coordinates: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        qkv = self.qkv(tokens).view(tokens.shape[0], 3, self.heads, self.head_dim)
        query, key, value = qkv.unbind(dim=1)
        query = _apply_rope_heads(query, coordinates)
        key = _apply_rope_heads(key, coordinates)
        if flash_attn_varlen_qkvpacked_func is not None and tokens.is_cuda:
            packed = torch.stack((query, key, value), dim=1)
            attended = flash_attn_varlen_qkvpacked_func(
                packed,
                cu_seqlens,
                max_seqlen,
                0.0,
                softmax_scale=None,
                causal=False,
                deterministic=True,
            )
        else:
            attended = _fallback_varlen_attention(query, key, value, cu_seqlens)
        return self.proj(attended.reshape(tokens.shape[0], self.width))


class LayerScaleBlock(nn.Module):
    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        if config.drop_path != 0:
            raise ValueError("drop path is fixed at zero")
        self.norm1 = nn.LayerNorm(config.width)
        self.attn = VarlenAttention(config.width, config.heads)
        self.norm2 = nn.LayerNorm(config.width)
        hidden = int(config.width * config.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(config.width, hidden),
            nn.GELU(),
            nn.Linear(hidden, config.width),
        )
        self.gamma1 = nn.Parameter(torch.full((config.width,), config.layer_scale))
        self.gamma2 = nn.Parameter(torch.full((config.width,), config.layer_scale))

    def forward(
        self,
        tokens: torch.Tensor,
        coordinates: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        tokens = tokens + self.gamma1 * self.attn(
            self.norm1(tokens), coordinates, cu_seqlens, max_seqlen
        )
        return tokens + self.gamma2 * self.mlp(self.norm2(tokens))


class ViT3D(nn.Module):
    def __init__(
        self,
        config: EncoderConfig,
        *,
        activation_checkpointing: bool = True,
        token_bucket_multiple: int | None = None,
    ) -> None:
        super().__init__()
        # Accessing head_dim performs the required divisibility assertion.
        _ = config.head_dim
        self.config = config
        self.blocks = nn.ModuleList(
            [LayerScaleBlock(config) for _ in range(config.depth)]
        )
        self.norm = nn.LayerNorm(config.width)
        self.activation_checkpointing = activation_checkpointing
        self.token_bucket_multiple = token_bucket_multiple

    def compile_blocks(self) -> None:
        """Compile each transformer block independently for bounded graphs."""
        for block in self.blocks:
            block.forward = torch.compile(block.forward, dynamic=False)

    def forward(
        self,
        tokens: torch.Tensor,
        coordinates: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        original_token_count = tokens.shape[0]
        if self.token_bucket_multiple is not None:
            boundaries = cu_seqlens.detach().cpu().tolist()
            lengths = [
                int(stop - start)
                for start, stop in zip(boundaries[:-1], boundaries[1:])
            ]
            tokens, coordinates, lengths, _ = pad_token_bucket(
                tokens,
                coordinates,
                lengths,
                multiple=self.token_bucket_multiple,
            )
            cu_seqlens = cu_seqlens_from_lengths(lengths, tokens.device)
            max_seqlen = max(lengths)
        for block in self.blocks:
            if self.activation_checkpointing and torch.is_grad_enabled():
                tokens = checkpoint(
                    block,
                    tokens,
                    coordinates,
                    cu_seqlens,
                    max_seqlen,
                    use_reentrant=False,
                )
            else:
                tokens = block(tokens, coordinates, cu_seqlens, max_seqlen)
        return self.norm(tokens)[:original_token_count]


def cu_seqlens_from_lengths(lengths: list[int], device: torch.device) -> torch.Tensor:
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("all variable-length sequences must be nonempty")
    return torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()],
        device=device,
        dtype=torch.int32,
    )


def pad_token_bucket(
    tokens: torch.Tensor,
    coordinates: torch.Tensor,
    lengths: list[int],
    *,
    multiple: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int], int]:
    """Append an isolated padding sequence to quantise the flat token shape."""
    if multiple <= 0:
        raise ValueError("bucket multiple must be positive")
    padding = (-tokens.shape[0]) % multiple
    if padding == 0:
        return tokens, coordinates, lengths, 0
    tokens = torch.cat((tokens, tokens.new_zeros((padding, tokens.shape[1]))), dim=0)
    coordinates = torch.cat((coordinates, coordinates.new_zeros((padding, 3))), dim=0)
    return tokens, coordinates, [*lengths, padding], padding
