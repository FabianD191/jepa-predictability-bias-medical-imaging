"""Shared numerical helpers for the manuscript analysis."""

from __future__ import annotations


def _holm(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues, key=pvalues.get)
    result, running, m = {}, 0.0, len(ordered)
    for rank, name in enumerate(ordered):
        running = max(running, (m - rank) * pvalues[name])
        result[name] = min(1.0, running)
    return result


def _bh(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues, key=pvalues.get, reverse=True)
    result, running, m = {}, 1.0, len(ordered)
    for reverse_rank, name in enumerate(ordered, start=1):
        running = min(running, pvalues[name] * m / (m - reverse_rank + 1))
        result[name] = min(1.0, running)
    return result
