"""Frozen in-project encoder producing the model-independent A1 contract."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ctjepa.data.batching import maximum_patch_grid_zyx
from ctjepa.data.gpu_transforms import PATCH_SIZE_MM
from ctjepa.data.stage4 import read_record
from ctjepa.evaluation.contracts import EmbeddingProvenance, ScanEmbedding
from ctjepa.evaluation.geometry import TokenGeometry
from ctjepa.models.vit3d import MODEL_VARIANTS, ViT3D, cu_seqlens_from_lengths

HU_WINDOWS = ((-1350.0, 150.0), (-160.0, 240.0), (-500.0, 1300.0))


@dataclass(frozen=True)
class FrozenEncoderConfig:
    """Native geometry for the manuscript frozen encoder."""

    variant: str
    state_key: str
    patch_size_zyx: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    maximum_extent_mm: float = 480.0
    input_upsample: int = 1

    def __post_init__(self) -> None:
        if self.variant not in MODEL_VARIANTS:
            raise ValueError(f"unknown variant {self.variant}")
        if self.state_key not in {"student", "teacher"}:
            raise ValueError("state_key must be explicitly student or teacher")
        if any(
            v <= 0
            for v in (*self.patch_size_zyx, *self.spacing_xyz, self.maximum_extent_mm)
        ):
            raise ValueError("geometry values must be positive")
        if self.input_upsample != 1:
            raise ValueError(
                "the manuscript encoder uses native spacing (input_upsample=1)"
            )

    @property
    def effective_spacing_xyz(self) -> tuple[float, float, float]:
        """Spacing the encoder sees, after any upsampling."""
        return tuple(v / self.input_upsample for v in self.spacing_xyz)

    @property
    def token_extent_mm_xyz(self) -> tuple[float, float, float]:
        patch_xyz = tuple(reversed(self.patch_size_zyx))
        return tuple(p * s for p, s in zip(patch_xyz, self.effective_spacing_xyz))


@dataclass(frozen=True)
class PreparedScan:
    sample_id: str
    channels: torch.Tensor
    occupancy: torch.Tensor
    keep: torch.Tensor
    rope_coordinates_zyx: torch.Tensor
    coords_mm: np.ndarray
    token_extent_mm: np.ndarray
    grid_shape_zyx: tuple[int, int, int]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepare(
    row: Mapping[str, Any],
    stage4_root: Path,
    config: FrozenEncoderConfig,
    device: torch.device,
) -> PreparedScan:
    image_np, body_np, metadata = read_record(
        stage4_root / str(row["shard_path"]),
        int(row["byte_offset"]),
        int(row["byte_length"]),
    )
    spacing = tuple(float(v) for v in metadata["spacing_xyz"])
    if not np.allclose(spacing, config.spacing_xyz, atol=1e-7):
        raise RuntimeError(
            f"{row['sample_id']}: spacing {spacing} != config {config.spacing_xyz}"
        )
    image = torch.as_tensor(image_np, device=device)
    body = torch.as_tensor(body_np, device=device)
    starts = []
    slices = []
    spacing_zyx = tuple(reversed(config.effective_spacing_xyz))
    maximum_grid = maximum_patch_grid_zyx(
        patch_size_zyx=config.patch_size_zyx,
        spacing_zyx=spacing_zyx,
        maximum_extent_mm=config.maximum_extent_mm,
    )
    for size, patch, cap in zip(image.shape, config.patch_size_zyx, maximum_grid):
        excess = max(0, int(size) - cap * patch)
        start = excess // 2
        starts.append(start)
        slices.append(slice(start, min(int(size), start + cap * patch)))
    image = image[tuple(slices)]
    body = body[tuple(slices)]
    pads = [
        (-int(size)) % patch for size, patch in zip(image.shape, config.patch_size_zyx)
    ]
    padding = (0, pads[2], 0, pads[1], 0, pads[0])
    image = F.pad(image, padding, value=-1024)
    body = F.pad(body, padding, value=0)
    image_f = image.to(torch.float32)
    channels = torch.stack(
        [image_f.clamp(lo, hi).sub(lo).div(hi - lo) for lo, hi in HU_WINDOWS]
    )
    occupancy = F.avg_pool3d(
        body.to(torch.float32)[None, None],
        kernel_size=config.patch_size_zyx,
        stride=config.patch_size_zyx,
    )[0, 0]
    keep = occupancy.flatten() > 0
    if not bool(keep.any()):
        raise RuntimeError(f"{row['sample_id']}: no occupied tokens")
    axes = [
        torch.arange(n, device=device, dtype=torch.float32) for n in occupancy.shape
    ]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    bbox_min = (
        torch.nonzero(occupancy > 0, as_tuple=False).amin(dim=0).to(torch.float32)
    )
    step_units = torch.tensor(
        [
            patch * spacing / PATCH_SIZE_MM
            for patch, spacing in zip(config.patch_size_zyx, spacing_zyx)
        ],
        device=device,
        dtype=torch.float32,
    )
    rope = ((grid - bbox_min) * step_units).reshape(-1, 3)
    # The crop bbox is recorded on the stored grid, so it scales with upsampling.
    bbox = [
        v * config.input_upsample
        for v in metadata["crop_bbox_zyx_exclusive_on_resampled_grid"]
    ]
    geometry = TokenGeometry(
        spacing_xyz=config.effective_spacing_xyz, patch_size_zyx=config.patch_size_zyx
    )
    coords = geometry.occupied_centres_mm(
        grid_shape_zyx=occupancy.shape,
        keep=keep.cpu().numpy(),
        crop_start_zyx=bbox[:3],
        window_start_zyx=starts,
    )
    return PreparedScan(
        str(row["sample_id"]),
        channels,
        occupancy.flatten(),
        keep,
        rope,
        coords,
        geometry.token_extent_mm,
        tuple(int(v) for v in occupancy.shape),
    )


def _stack(items: list[PreparedScan]) -> torch.Tensor:
    maximum = tuple(max(int(x.channels.shape[a + 1]) for x in items) for a in range(3))
    values = []
    for item in items:
        shape = item.channels.shape[1:]
        values.append(
            F.pad(
                item.channels,
                (
                    0,
                    maximum[2] - shape[2],
                    0,
                    maximum[1] - shape[1],
                    0,
                    maximum[0] - shape[0],
                ),
                value=0.0,
            )
        )
    return torch.stack(values)


class FrozenProjectEncoder:
    def __init__(
        self,
        checkpoint_path: Path | str,
        config: FrozenEncoderConfig,
        stage4_root: Path | str,
        *,
        device: str | torch.device = "cuda",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.config = config
        self.stage4_root = Path(stage4_root)
        self.device = torch.device(device)
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        resolved = state.get("resolved_config", {}).get("model", {})
        if resolved.get("variant") not in (None, config.variant):
            raise RuntimeError("checkpoint/config variant mismatch")
        selected = state[config.state_key]
        weight = selected["patch_embed.projection.weight"]
        expected = (MODEL_VARIANTS[config.variant].width, 3, *config.patch_size_zyx)
        if tuple(weight.shape) != expected:
            raise RuntimeError(
                f"checkpoint patch weight {tuple(weight.shape)} != {expected}"
            )
        self.projection = nn.Conv3d(
            3,
            expected[0],
            kernel_size=config.patch_size_zyx,
            stride=config.patch_size_zyx,
        ).to(self.device)
        self.encoder = ViT3D(
            MODEL_VARIANTS[config.variant], activation_checkpointing=False
        ).to(self.device)
        self.projection.load_state_dict(
            {"weight": weight, "bias": selected["patch_embed.projection.bias"]}
        )
        encoder_state = {
            k.removeprefix("encoder."): v
            for k, v in selected.items()
            if k.startswith("encoder.")
        }
        self.encoder.load_state_dict(encoder_state)
        self.projection.eval()
        self.encoder.eval()
        self._provenance = EmbeddingProvenance(
            producer="ctjepa_frozen_encoder",
            producer_config=asdict(config),
            data_path=str(self.stage4_root),
            checkpoint_path=str(self.checkpoint_path),
            checkpoint_sha256=sha256_file(self.checkpoint_path),
        )

    @property
    def provenance(self) -> EmbeddingProvenance:
        return self._provenance

    @torch.inference_mode()
    def produce(
        self, scan_rows: Iterable[Mapping[str, Any]], *, batch_size: int = 2
    ) -> Iterable[ScanEmbedding]:
        rows = list(scan_rows)
        for start in range(0, len(rows), batch_size):
            items = [
                _prepare(row, self.stage4_root, self.config, self.device)
                for row in rows[start : start + batch_size]
            ]
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
            ):
                embedded = self.projection(_stack(items))
                parts = []
                coordinates = []
                lengths = []
                for b, item in enumerate(items):
                    z, y, x = item.grid_shape_zyx
                    local = (
                        embedded[b, :, :z, :y, :x].flatten(1).transpose(0, 1)[item.keep]
                    )
                    parts.append(local)
                    coordinates.append(
                        item.rope_coordinates_zyx[item.keep].to(local.dtype)
                    )
                    lengths.append(local.shape[0])
                tokens = torch.cat(parts)
                rope = torch.cat(coordinates)
                features = self.encoder(
                    tokens,
                    rope,
                    cu_seqlens_from_lengths(lengths, self.device),
                    max(lengths),
                )
            offset = 0
            for item, length in zip(items, lengths):
                local = features[offset : offset + length].float().cpu().numpy()
                offset += length
                yield ScanEmbedding(
                    sample_id=item.sample_id,
                    tokens=local,
                    coords_mm=item.coords_mm,
                    occupancy=item.occupancy[item.keep].float().cpu().numpy(),
                    token_extent_mm=item.token_extent_mm,
                    pooled=local.astype(np.float64).mean(axis=0).astype(np.float32),
                ).validate()


def stage4_rows(
    index_path: Path | str, sample_ids: Iterable[str]
) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    wanted = set(sample_ids)
    columns = ["sample_id", "shard_path", "byte_offset", "byte_length"]
    rows = [
        r
        for r in pq.read_table(Path(index_path), columns=columns).to_pylist()
        if r["sample_id"] in wanted
    ]
    if len(rows) != len(wanted):
        raise RuntimeError(f"Stage4 index join lost {len(wanted) - len(rows)} scans")
    return sorted(rows, key=lambda r: r["sample_id"])
