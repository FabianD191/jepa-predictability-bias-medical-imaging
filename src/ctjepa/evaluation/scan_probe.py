"""COLIPRI-style token aggregation probes for frozen 3-D CT embeddings.

The five pooling mechanisms and four learning rates follow Wald et al.
(COLIPRI), arXiv:2510.15042v3, Appendix C.2:
https://arxiv.org/abs/2510.15042v3
The encoder is deliberately absent from this module: callers pass
cached frozen token sequences, so all 20 candidates can share the same encoder
result without retaining an encoder graph or repeatedly reading a checkpoint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn

POOLING_METHODS = (
    "mean",
    "max",
    "learned_attention",
    "mean_attention",
    "multi_learned_attention",
)
LEARNING_RATES = (3e-3, 1e-2, 3e-2, 1e-1)


def _validate_inputs(tokens: torch.Tensor, valid_mask: torch.Tensor) -> None:
    if tokens.ndim != 3:
        raise ValueError("tokens must have shape [batch, length, width]")
    if valid_mask.shape != tokens.shape[:2]:
        raise ValueError("valid_mask must have shape [batch, length]")
    if valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be Boolean")
    if not valid_mask.any(dim=1).all():
        raise ValueError("every sequence must contain at least one valid token")


def masked_mean(tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Mean over valid tokens, matching COLIPRI's masked-mean implementation."""
    _validate_inputs(tokens, valid_mask)
    weights = valid_mask.unsqueeze(-1).to(tokens.dtype)
    return (tokens * weights).sum(dim=1) / weights.sum(dim=1)


def masked_max(tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Element-wise maximum over valid tokens."""
    _validate_inputs(tokens, valid_mask)
    fill = torch.finfo(tokens.dtype).min
    return tokens.masked_fill(~valid_mask.unsqueeze(-1), fill).amax(dim=1)


class MeanPool(nn.Module):
    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return masked_mean(tokens, valid_mask)


class MaxPool(nn.Module):
    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return masked_max(tokens, valid_mask)


class AttentionPool(nn.Module):
    """One-query multi-head attention with a mean or learned query.

    The mean-query variant is structurally identical to the public COLIPRI
    ``AttentionPool1D``.  COLIPRI does not publish its single learned-query
    class, so that query uses the same normal initialisation divided by
    ``sqrt(width)`` as its released four-query implementation.
    """

    def __init__(
        self,
        width: int,
        heads: int,
        *,
        learned_queries: int | None,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"width {width} must be divisible by heads {heads}")
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.learned_queries = learned_queries
        if learned_queries is None:
            self.register_parameter("query", None)
        elif learned_queries < 1:
            raise ValueError("learned_queries must be positive")
        else:
            self.query = nn.Parameter(
                torch.randn(1, learned_queries, width) / math.sqrt(width)
            )

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        _validate_inputs(tokens, valid_mask)
        if self.learned_queries is None:
            query = masked_mean(tokens, valid_mask).unsqueeze(1)
        else:
            query = self.query.expand(tokens.shape[0], -1, -1)
        pooled, _ = self.attention(
            query,
            tokens,
            tokens,
            key_padding_mask=~valid_mask,
            need_weights=False,
        )
        return pooled.mean(dim=1)


class ScanProbe(nn.Module):
    """A sequence pooler followed by an 18-output affine classifier."""

    def __init__(
        self,
        width: int,
        outputs: int,
        pooling: str,
        *,
        heads: int = 12,
    ) -> None:
        super().__init__()
        if pooling == "mean":
            pooler: nn.Module = MeanPool()
        elif pooling == "max":
            pooler = MaxPool()
        elif pooling == "learned_attention":
            pooler = AttentionPool(width, heads, learned_queries=1)
        elif pooling == "mean_attention":
            pooler = AttentionPool(width, heads, learned_queries=None)
        elif pooling == "multi_learned_attention":
            pooler = AttentionPool(width, heads, learned_queries=4)
        else:
            raise ValueError(f"pooling must be one of {POOLING_METHODS}")
        self.pooling = pooling
        self.pooler = pooler
        self.classifier = nn.Linear(width, outputs)

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pooler(tokens, valid_mask))


def learning_rate_key(value: float) -> str:
    return f"{value:.0e}".replace("+", "").replace("-", "m")


@dataclass(frozen=True)
class CandidateSpec:
    key: str
    pooling: str
    learning_rate: float


class ScanProbeGrid(nn.Module):
    """The 5 x 4 candidate grid, kept in one checkpoint and optimizer."""

    def __init__(
        self,
        width: int,
        outputs: int,
        *,
        pooling_methods: Iterable[str] = POOLING_METHODS,
        learning_rates: Iterable[float] = LEARNING_RATES,
        heads: int = 12,
    ) -> None:
        super().__init__()
        methods = tuple(pooling_methods)
        rates = tuple(float(value) for value in learning_rates)
        unknown = set(methods) - set(POOLING_METHODS)
        if unknown:
            raise ValueError(f"unknown pooling methods: {sorted(unknown)}")
        if not methods or not rates:
            raise ValueError("the probe grid must contain at least one candidate")
        if any(value <= 0 for value in rates):
            raise ValueError("learning rates must be positive")
        specs = []
        modules = {}
        for pooling in methods:
            for rate in rates:
                key = f"{pooling}__lr_{learning_rate_key(rate)}"
                specs.append(CandidateSpec(key, pooling, rate))
                modules[key] = ScanProbe(width, outputs, pooling, heads=heads)
        self.specs = tuple(specs)
        self.candidates = nn.ModuleDict(modules)

    def optimizer(
        self,
        *,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
    ) -> torch.optim.SGD:
        groups = [
            {
                "params": self.candidates[spec.key].parameters(),
                "lr": spec.learning_rate,
                "candidate": spec.key,
            }
            for spec in self.specs
        ]
        return torch.optim.SGD(groups, momentum=momentum, weight_decay=weight_decay)

    def spec(self, key: str) -> CandidateSpec:
        for spec in self.specs:
            if spec.key == key:
                return spec
        raise KeyError(key)
