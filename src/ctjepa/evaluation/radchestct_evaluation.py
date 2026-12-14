"""Encoder identity checks for the frozen CT-RATE to RAD transfer."""

from ctjepa.evaluation.pack import EmbeddingPack


def assert_same_encoder(left: EmbeddingPack, right: EmbeddingPack) -> None:
    """Require identical checkpoint and encoder geometry for external transfer."""
    keys = ("checkpoint_sha256", "producer", "producer_config")
    differences = [
        key for key in keys if left.provenance.get(key) != right.provenance.get(key)
    ]
    if differences:
        raise RuntimeError(f"embedding packs differ in provenance: {differences}")
