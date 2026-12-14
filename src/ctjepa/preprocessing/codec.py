from __future__ import annotations

import hashlib
import io
import json
from typing import Any

import numpy as np
import zstandard as zstd


def encode_array(array: np.ndarray, level: int) -> tuple[bytes, dict[str, Any]]:
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
    raw = buffer.getvalue()
    compressed = zstd.ZstdCompressor(level=level, write_checksum=True).compress(raw)
    return compressed, {
        "codec": "zstd",
        "uncompressed_length": len(raw),
        "payload_sha256": hashlib.sha256(compressed).hexdigest(),
        "dtype": str(array.dtype),
        "shape": [int(x) for x in array.shape],
    }


def decode_array(payload: bytes) -> np.ndarray:
    raw = zstd.ZstdDecompressor().decompress(payload)
    return np.load(io.BytesIO(raw), allow_pickle=False)


def encode_json(value: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return payload, {
        "codec": "none",
        "uncompressed_length": len(payload),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }
