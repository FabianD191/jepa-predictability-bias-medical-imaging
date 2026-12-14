"""One evaluation run: which encoder, which geometry, and where its artifacts live.

Workflows read a descriptor instead of hardcoding a checkpoint hash, a model
variant or a token geometry. The geometry is derived from the checkpoint's own
`resolved_config`, so a descriptor cannot disagree with the model it names, and
a new checkpoint needs no code change.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from ctjepa.data.split_policy import MANUSCRIPT_POLICY, split_plan_info
from ctjepa.evaluation.runtime import configured_path

STATE_KEYS = ("student", "teacher")
TOKEN_DTYPES = ("float32", "float16")
DESCRIPTOR_FORMAT = "ctjepa-evaluation-run-v1"


def _tuple3(value: Any, name: str, cast) -> tuple:
    values = tuple(cast(v) for v in value)
    if len(values) != 3:
        raise ValueError(f"{name} needs three values, got {values}")
    if any(v <= 0 for v in values):
        raise ValueError(f"{name} must be positive, got {values}")
    return values


@dataclass(frozen=True)
class EncoderSpec:
    """Everything needed to rebuild the frozen encoder from a checkpoint."""

    variant: str
    state_key: str
    patch_size_zyx: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    maximum_extent_mm: float = 480.0
    # Kept in the descriptor schema; manuscript inputs always use native spacing.
    input_upsample: int = 1

    def __post_init__(self) -> None:
        if self.state_key not in STATE_KEYS:
            raise ValueError(f"state_key must be one of {STATE_KEYS}")
        object.__setattr__(
            self, "patch_size_zyx", _tuple3(self.patch_size_zyx, "patch_size_zyx", int)
        )
        object.__setattr__(
            self, "spacing_xyz", _tuple3(self.spacing_xyz, "spacing_xyz", float)
        )
        object.__setattr__(self, "maximum_extent_mm", float(self.maximum_extent_mm))
        object.__setattr__(self, "input_upsample", int(self.input_upsample))
        if self.maximum_extent_mm <= 0:
            raise ValueError("maximum_extent_mm must be positive")
        if self.input_upsample != 1:
            raise ValueError(
                "the manuscript encoder uses native spacing (input_upsample=1)"
            )

    @property
    def effective_spacing_xyz(self) -> tuple[float, float, float]:
        return tuple(v / self.input_upsample for v in self.spacing_xyz)

    @property
    def token_extent_mm(self) -> tuple[float, float, float]:
        """Physical token size in XYZ millimetres, after any upsampling."""
        patch_xyz = tuple(reversed(self.patch_size_zyx))
        return tuple(p * s for p, s in zip(patch_xyz, self.effective_spacing_xyz))

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "state_key": self.state_key,
            "patch_size_zyx": list(self.patch_size_zyx),
            "spacing_xyz": list(self.spacing_xyz),
            "maximum_extent_mm": self.maximum_extent_mm,
            "input_upsample": self.input_upsample,
        }


@dataclass(frozen=True)
class EvaluationRun:
    """A named evaluation of one checkpoint state, with its artifact layout."""

    name: str
    checkpoint: Path
    encoder: EncoderSpec
    stage4_root: Path
    plan: Path
    artifact_root: Path
    result_root: Path
    asset_root: Path
    token_dtype: str = "float32"
    checkpoint_sha256: str | None = None
    split_policy_id: str = MANUSCRIPT_POLICY
    split_membership_digest: str | None = None
    notes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or "/" in self.name:
            raise ValueError(f"name must be a nonempty path segment, got {self.name!r}")
        if self.token_dtype not in TOKEN_DTYPES:
            raise ValueError(f"token_dtype must be one of {TOKEN_DTYPES}")
        for attribute in (
            "checkpoint",
            "stage4_root",
            "plan",
            "artifact_root",
            "result_root",
            "asset_root",
        ):
            object.__setattr__(self, attribute, Path(getattr(self, attribute)))

    # -- artifact layout ---------------------------------------------------
    # One directory per run keeps caches from different checkpoints, states or
    # geometries from ever sharing a manifest.

    @property
    def index(self) -> Path:
        return self.stage4_root / "index.parquet"

    @property
    def run_root(self) -> Path:
        return self.artifact_root / self.name

    @property
    def embedding_root(self) -> Path:
        return self.run_root / "embeddings"

    @property
    def token_label_root(self) -> Path:
        return self.run_root / "token-labels"

    @property
    def lesion_root(self) -> Path:
        return self.run_root / "lesions"

    @property
    def results(self) -> Path:
        return self.result_root / self.name

    @property
    def assets(self) -> Path:
        return self.asset_root / self.name

    # -- construction ------------------------------------------------------

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Path | str,
        *,
        state_key: str,
        name: str,
        artifact_root: Path | str | None = None,
        result_root: Path | str | None = None,
        asset_root: Path | str | None = None,
        stage4_root: Path | str | None = None,
        plan: Path | str | None = None,
        token_dtype: str = "float32",
        input_upsample: int = 1,
        compute_sha256: bool = True,
    ) -> "EvaluationRun":
        """Derive the encoder geometry from the checkpoint's own resolved config.

        Loading a checkpoint is expensive, so this is the one-time builder: save
        the result and let workflows read the JSON.
        """
        import torch

        checkpoint = Path(checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state_key not in state:
            raise RuntimeError(f"{checkpoint}: no '{state_key}' state in checkpoint")
        config = state.get("resolved_config")
        if not config:
            raise RuntimeError(
                f"{checkpoint}: no resolved_config; geometry cannot be derived"
            )
        model = config.get("model") or {}
        data = config.get("data") or {}
        paths = config.get("paths") or {}
        missing = [
            key
            for key, source in (
                ("model.variant", model.get("variant")),
                ("data.patch_size_zyx", data.get("patch_size_zyx")),
                ("data.spacing_xyz", data.get("spacing_xyz")),
            )
            if source is None
        ]
        if missing:
            raise RuntimeError(f"{checkpoint}: resolved_config lacks {missing}")
        encoder = EncoderSpec(
            variant=str(model["variant"]),
            state_key=state_key,
            patch_size_zyx=data["patch_size_zyx"],
            spacing_xyz=data["spacing_xyz"],
            maximum_extent_mm=data.get("maximum_extent_mm", 480.0),
            input_upsample=input_upsample,
        )
        weight = state[state_key].get("patch_embed.projection.weight")
        if weight is None:
            raise RuntimeError(f"{checkpoint}: '{state_key}' has no patch embedding")
        if tuple(weight.shape)[1:] != (3, *encoder.patch_size_zyx):
            raise RuntimeError(
                f"{checkpoint}: patch weight {tuple(weight.shape)} contradicts "
                f"resolved_config patch {encoder.patch_size_zyx}"
            )
        position = state.get("position") or {}
        plan_path = Path(
            plan
            or paths.get("sampling_metadata")
            or configured_path(
                "CTJEPA_SAMPLING_METADATA", "data/sampling-metadata.parquet"
            )
        )
        expected_policy = str(data.get("split_policy_id", MANUSCRIPT_POLICY))
        split_info = split_plan_info(plan_path, expected_policy=expected_policy)
        checkpoint_split_digest = data.get("split_membership_digest")
        if (
            checkpoint_split_digest
            and checkpoint_split_digest != split_info["split_membership_digest"]
        ):
            raise RuntimeError(
                f"{checkpoint}: sampling sidecar membership does not match the "
                "checkpoint's split digest"
            )
        del state
        return cls(
            name=name,
            checkpoint=checkpoint,
            encoder=encoder,
            stage4_root=Path(
                stage4_root or data.get("cache_root") or _default_stage4()
            ),
            plan=plan_path,
            artifact_root=Path(artifact_root or _default_artifact_root()),
            result_root=Path(result_root or _default_result_root()),
            asset_root=Path(asset_root or _default_asset_root()),
            token_dtype=token_dtype,
            checkpoint_sha256=sha256_file(checkpoint) if compute_sha256 else None,
            split_policy_id=split_info["split_policy_id"],
            split_membership_digest=split_info["split_membership_digest"],
            notes={
                k: v for k, v in position.items() if isinstance(v, (int, float, str))
            },
        )

    @classmethod
    def load(cls, path: Path | str) -> "EvaluationRun":
        raw = json.loads(Path(path).read_text())
        if raw.get("format") != DESCRIPTOR_FORMAT:
            raise RuntimeError(f"{path}: not a {DESCRIPTOR_FORMAT} descriptor")
        encoder = EncoderSpec(**raw["encoder"])
        return cls(
            name=raw["name"],
            checkpoint=Path(raw["checkpoint"]),
            encoder=encoder,
            stage4_root=Path(raw["stage4_root"]),
            plan=Path(raw["plan"]),
            artifact_root=Path(raw["artifact_root"]),
            result_root=Path(raw["result_root"]),
            asset_root=Path(raw["asset_root"]),
            token_dtype=raw.get("token_dtype", "float32"),
            checkpoint_sha256=raw.get("checkpoint_sha256"),
            split_policy_id=raw.get("split_policy_id", MANUSCRIPT_POLICY),
            split_membership_digest=raw.get("split_membership_digest"),
            notes=raw.get("notes", {}),
        )

    @classmethod
    def resolve(cls, source: Path | str | None = None) -> "EvaluationRun":
        """The entry point every workflow uses: an explicit file, or the env."""
        source = source or os.environ.get("CTJEPA_EVAL_RUN")
        if not source:
            raise RuntimeError(
                "no evaluation run descriptor: pass --run or set CTJEPA_EVAL_RUN "
                "(build one with python -m scripts.configure_evaluation)"
            )
        return cls.load(source)

    # -- use ---------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": DESCRIPTOR_FORMAT,
            "name": self.name,
            "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": self.checkpoint_sha256,
            "split_policy_id": self.split_policy_id,
            "split_membership_digest": self.split_membership_digest,
            "encoder": self.encoder.to_dict(),
            "stage4_root": str(self.stage4_root),
            "plan": str(self.plan),
            "artifact_root": str(self.artifact_root),
            "result_root": str(self.result_root),
            "asset_root": str(self.asset_root),
            "token_dtype": self.token_dtype,
            "notes": dict(self.notes),
        }

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return path

    def with_state(self, state_key: str, *, name: str | None = None) -> "EvaluationRun":
        """The same checkpoint read from the other state, in its own directory."""
        if state_key == self.encoder.state_key:
            return self
        suffix = self.name.removesuffix(f"-{self.encoder.state_key}")
        return replace(
            self,
            name=name or f"{suffix}-{state_key}",
            encoder=replace(self.encoder, state_key=state_key),
        )

    def frozen_encoder_config(self):
        from ctjepa.evaluation.extraction import FrozenEncoderConfig

        return FrozenEncoderConfig(
            self.encoder.variant,
            self.encoder.state_key,
            self.encoder.patch_size_zyx,
            self.encoder.spacing_xyz,
            self.encoder.maximum_extent_mm,
            self.encoder.input_upsample,
        )

    def verify_checkpoint(self) -> str:
        """Recompute the checkpoint digest and refuse a descriptor that drifted."""
        digest = sha256_file(self.checkpoint)
        if self.checkpoint_sha256 and digest != self.checkpoint_sha256:
            raise RuntimeError(
                f"{self.checkpoint}: sha256 {digest} != descriptor "
                f"{self.checkpoint_sha256}"
            )
        return digest


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_stage4() -> Path:
    return configured_path("CTJEPA_MODEL_CACHE", "data/model-cache")


def _default_artifact_root() -> Path:
    return configured_path("CTJEPA_EVAL_ARTIFACT_ROOT", "data/evaluation")


def _default_result_root() -> Path:
    return configured_path("CTJEPA_EVAL_RESULT_ROOT", "results/evaluation")


def _default_asset_root() -> Path:
    return configured_path("CTJEPA_EVAL_ASSET_ROOT", "results/figures")
