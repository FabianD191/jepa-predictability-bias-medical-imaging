"""Encoder-independent scan-embedding contract used by frozen-representation analyses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol

import numpy as np

COORDINATE_FRAME = "canonical_patient_xyz_mm_from_resampled_grid_origin"


@dataclass(frozen=True)
class ScanEmbedding:
    """One scan represented by occupied tokens in a physical coordinate frame."""

    sample_id: str
    tokens: np.ndarray
    coords_mm: np.ndarray
    occupancy: np.ndarray
    token_extent_mm: np.ndarray
    pooled: np.ndarray
    coordinate_frame: str = COORDINATE_FRAME

    def validate(self, *, pooled_atol: float = 2e-5) -> "ScanEmbedding":
        tokens, coords = np.asarray(self.tokens), np.asarray(self.coords_mm)
        occupancy, extent = np.asarray(self.occupancy), np.asarray(self.token_extent_mm)
        pooled = np.asarray(self.pooled)
        if not self.sample_id:
            raise ValueError("sample_id must be nonempty")
        if tokens.ndim != 2 or tokens.shape[0] == 0:
            raise ValueError(f"tokens must be nonempty (N,D), got {tokens.shape}")
        if coords.shape != (tokens.shape[0], 3):
            raise ValueError(f"coords_mm {coords.shape} does not match token count")
        if occupancy.shape != (tokens.shape[0],):
            raise ValueError(f"occupancy {occupancy.shape} does not match token count")
        if extent.shape != (3,) or np.any(extent <= 0):
            raise ValueError(f"token_extent_mm must be positive XYZ, got {extent}")
        if pooled.shape != (tokens.shape[1],):
            raise ValueError(
                f"pooled {pooled.shape} does not match width {tokens.shape[1]}"
            )
        for name, value in (
            ("tokens", tokens),
            ("coords_mm", coords),
            ("occupancy", occupancy),
            ("token_extent_mm", extent),
            ("pooled", pooled),
        ):
            if (
                not np.issubdtype(value.dtype, np.floating)
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"{name} must contain finite floating-point values")
        if np.any((occupancy < 0) | (occupancy > 1)):
            raise ValueError("occupancy must lie in [0,1]")
        if self.coordinate_frame != COORDINATE_FRAME:
            raise ValueError(f"unsupported coordinate frame {self.coordinate_frame!r}")
        if not np.allclose(
            pooled,
            tokens.astype(np.float64).mean(axis=0),
            atol=pooled_atol,
            rtol=pooled_atol,
        ):
            raise ValueError("pooled is not the mean of tokens")
        return self


@dataclass(frozen=True)
class EmbeddingProvenance:
    producer: str
    producer_config: Mapping[str, Any]
    data_path: str
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    coordinate_frame: str = COORDINATE_FRAME

    def to_dict(self) -> dict[str, Any]:
        return {
            "producer": self.producer,
            "producer_config": dict(self.producer_config),
            "data_path": self.data_path,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "coordinate_frame": self.coordinate_frame,
        }


class EmbeddingProducer(Protocol):
    @property
    def provenance(self) -> EmbeddingProvenance: ...
    def produce(
        self, scan_rows: Iterable[Mapping[str, Any]]
    ) -> Iterable[ScanEmbedding]: ...


def load_embedding_npz(path: Path | str) -> ScanEmbedding:
    with np.load(Path(path), allow_pickle=False) as value:
        result = ScanEmbedding(
            sample_id=str(value["sample_id"].item()),
            tokens=value["tokens"],
            coords_mm=value["coords_mm"],
            occupancy=value["occupancy"],
            token_extent_mm=value["token_extent_mm"],
            pooled=value["pooled"],
            coordinate_frame=str(value["coordinate_frame"].item()),
        )
    return result.validate()
