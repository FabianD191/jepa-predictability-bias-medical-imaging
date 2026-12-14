"""Contiguous-record stage4 cache format.

Each record is independently addressable and contains an inline JSON header,
raw little-endian int16 HU voxels, and a bit-packed binary body mask.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

MAGIC = b"CTJ4R001"
PREFIX = struct.Struct("<8sQQQ")


def encode_record(
    image: np.ndarray, body: np.ndarray, metadata: dict[str, Any]
) -> bytes:
    if image.dtype != np.int16 or image.ndim != 3:
        raise ValueError(
            f"stage4 image must be 3-D int16, got {image.dtype}/{image.shape}"
        )
    if body.shape != image.shape or body.dtype != np.uint8:
        raise ValueError("stage4 body must be uint8 and match image shape")
    image_le = np.ascontiguousarray(image.astype("<i2", copy=False))
    packed_body = np.packbits(np.ascontiguousarray(body).reshape(-1), bitorder="little")
    header = dict(metadata)
    header.update(
        {
            "format": "ctjepa-stage4-record-v1",
            "shape_zyx": [int(value) for value in image.shape],
            "image_dtype": "<i2",
            "body_encoding": "numpy-packbits-little",
            "body_voxels": int(body.size),
        }
    )
    header_bytes = json.dumps(
        header, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    image_bytes = memoryview(image_le).cast("B")
    return b"".join(
        (
            PREFIX.pack(MAGIC, len(header_bytes), image_le.nbytes, packed_body.nbytes),
            header_bytes,
            image_bytes,
            memoryview(packed_body).cast("B"),
        )
    )


def read_record(
    shard_path: Path | str, byte_offset: int, byte_length: int
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with Path(shard_path).open("rb") as handle:
        handle.seek(byte_offset)
        return read_record_from(handle, expected_length=byte_length)


def read_record_from(
    handle: BinaryIO, *, expected_length: int | None = None
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    prefix = handle.read(PREFIX.size)
    if len(prefix) != PREFIX.size:
        raise IOError("truncated stage4 record prefix")
    magic, header_length, image_length, body_length = PREFIX.unpack(prefix)
    if magic != MAGIC:
        raise ValueError(f"unexpected stage4 record magic {magic!r}")
    record_length = PREFIX.size + header_length + image_length + body_length
    if expected_length is not None and record_length != expected_length:
        raise ValueError(
            f"index length {expected_length} != record length {record_length}"
        )
    header_bytes = handle.read(header_length)
    image_bytes = handle.read(image_length)
    body_bytes = handle.read(body_length)
    if any(
        len(actual) != expected
        for actual, expected in (
            (header_bytes, header_length),
            (image_bytes, image_length),
            (body_bytes, body_length),
        )
    ):
        raise IOError("truncated stage4 record payload")
    metadata = json.loads(header_bytes)
    shape = tuple(int(value) for value in metadata["shape_zyx"])
    image = np.frombuffer(image_bytes, dtype="<i2").reshape(shape).copy()
    body = np.unpackbits(
        np.frombuffer(body_bytes, dtype=np.uint8),
        bitorder="little",
        count=int(metadata["body_voxels"]),
    ).reshape(shape)
    return image, body, metadata
