from __future__ import annotations

import hashlib


def deterministic_split(group_id: str, seed: str, ratios: list[float]) -> str:
    digest = hashlib.sha256(f"{seed}\0{group_id}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / float(1 << 64)
    train_edge = float(ratios[0])
    val_edge = train_edge + float(ratios[1])
    if value < train_edge:
        return "train"
    if value < val_edge:
        return "val"
    return "test"
