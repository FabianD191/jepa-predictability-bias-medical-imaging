"""Fixed held-out online probes used only as collapse early warnings."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import zstandard as zstd
from torch import nn

from ctjepa.data.gpu_transforms import cap_to_patch_window, prepare_volume
from ctjepa.data.stage4 import read_record
from ctjepa.models.jepa import CTJEPA

PREFIX = struct.Struct("<QQQ")
PROBE_METADATA_KEY = b"ctjepa_online_probe"


def read_probe_labels(path: Path, offset: int) -> np.ndarray:
    with path.open("rb") as handle:
        handle.seek(offset)
        header_length, payload_length, voxels = PREFIX.unpack(handle.read(PREFIX.size))
        header = json.loads(handle.read(header_length))
        payload = handle.read(payload_length)
    raw = zstd.ZstdDecompressor().decompress(payload)
    shape = tuple(int(value) for value in header["shape_zyx"])
    result = np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
    if result.size != voxels:
        raise IOError("online-probe label record length mismatch")
    return result


def _patch_majority(
    labels: torch.Tensor, patch_size_zyx: tuple[int, int, int]
) -> torch.Tensor:
    z, y, x = (int(value) for value in labels.shape)
    pz, py, px = patch_size_zyx
    padding = (0, (-x) % px, 0, (-y) % py, 0, (-z) % pz)
    labels = F.pad(labels, padding, value=0)
    gz, gy, gx = labels.shape[0] // pz, labels.shape[1] // py, labels.shape[2] // px
    patches = (
        labels.reshape(gz, pz, gy, py, gx, px)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(gz * gy * gx, pz * py * px)
    )
    maximum_label = int(patches.max())
    if maximum_label == 0:
        return torch.zeros(patches.shape[0], dtype=labels.dtype, device=labels.device)
    organ_counts = torch.stack(
        [(patches == class_id).sum(dim=1) for class_id in range(1, maximum_label + 1)],
        dim=1,
    )
    counts, majority = organ_counts.max(dim=1)
    return torch.where(counts > 0, majority.to(labels.dtype) + 1, 0)


def _stratified_token_ids(
    token_labels: torch.Tensor,
    limit: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample foreground tokens while retaining every represented class."""
    labels = token_labels.cpu()
    foreground = torch.nonzero(labels > 0, as_tuple=False).flatten()
    if foreground.numel() <= limit:
        return foreground
    selected: list[torch.Tensor] = []
    represented = torch.unique(labels[foreground])
    quota = max(1, limit // int(represented.numel()))
    for class_id in represented:
        candidates = torch.nonzero(labels == class_id, as_tuple=False).flatten()
        order = torch.randperm(candidates.numel(), generator=generator)
        selected.append(candidates[order[: min(quota, candidates.numel())]])
    chosen = torch.cat(selected)
    if chosen.numel() < limit:
        available = torch.ones(labels.numel(), dtype=torch.bool)
        available[chosen] = False
        remainder = foreground[available[foreground]]
        order = torch.randperm(remainder.numel(), generator=generator)
        chosen = torch.cat((chosen, remainder[order[: limit - chosen.numel()]]))
    order = torch.randperm(chosen.numel(), generator=generator)
    return chosen[order[:limit]]


class OnlineProbe:
    def __init__(
        self,
        *,
        manifest_path: Path,
        label_path: Path,
        stage4_root: Path,
        organ_names: list[str],
        patch_size_zyx: tuple[int, int, int],
        spacing_zyx: tuple[float, float, float],
        maximum_patch_grid: tuple[int, int, int],
        tokens_per_scan: int = 512,
        linear_steps: int = 100,
        seed: int = 20260729,
        allow_missing: bool = False,
        minimum_scans: int = 8,
        expected_split_policy_id: str | None = None,
        expected_split_membership_digest: str | None = None,
    ) -> None:
        table = pq.read_table(manifest_path)
        self.rows = table.to_pylist()
        raw_metadata = (table.schema.metadata or {}).get(PROBE_METADATA_KEY)
        probe_metadata = json.loads(raw_metadata) if raw_metadata else {}
        probe_policy = str(probe_metadata.get("split_policy_id", "manuscript_v1"))
        if expected_split_policy_id and probe_policy != expected_split_policy_id:
            raise ValueError(
                f"online probe uses split policy {probe_policy!r}, expected "
                f"{expected_split_policy_id!r}"
            )
        probe_digest = probe_metadata.get("split_membership_digest")
        if (
            expected_split_membership_digest
            and probe_policy != "manuscript_v1"
            and probe_digest != expected_split_membership_digest
        ):
            raise ValueError(
                "online probe sampling membership does not match the training split"
            )
        self.label_path = label_path
        self.stage4_root = stage4_root
        self.organ_names = organ_names
        self.patch_size_zyx = patch_size_zyx
        self.spacing_zyx = spacing_zyx
        self.maximum_patch_grid = maximum_patch_grid
        self.tokens_per_scan = tokens_per_scan
        self.linear_steps = linear_steps
        self.seed = seed
        locations = pq.read_table(
            stage4_root / "index.parquet",
            columns=[
                "sample_id",
                "shard_path",
                "byte_offset",
                "byte_length",
                "shape_zyx",
            ],
        ).to_pylist()
        wanted = {row["sample_id"] for row in self.rows}
        self.locations = {
            row["sample_id"]: row for row in locations if row["sample_id"] in wanted
        }
        if self.locations.keys() != wanted:
            if not allow_missing:
                raise ValueError("fixed probe set is incomplete in Stage4")
            # A subset-staged cache (short test jobs) cannot hold the whole fixed
            # probe set. Restrict to what is present so the probe still exercises
            # its code path; production runs stage the full cache and never
            # take this branch.
            self.rows = [row for row in self.rows if row["sample_id"] in self.locations]
            if len(self.rows) < minimum_scans:
                raise ValueError(
                    f"subset cache holds only {len(self.rows)} probe scans; "
                    f"at least {minimum_scans} are required"
                )
        for row in self.rows:
            probe_shape = row.get("probe_shape_zyx")
            if probe_shape is None:
                continue
            cache_shape = self.locations[row["sample_id"]]["shape_zyx"]
            if tuple(probe_shape) != tuple(cache_shape):
                raise ValueError(
                    f"probe labels for {row['sample_id']} use geometry "
                    f"{tuple(probe_shape)}, but Stage4 uses {tuple(cache_shape)}"
                )

    @torch.no_grad()
    def _features(
        self, model: CTJEPA, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        features: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        split: list[torch.Tensor] = []
        scan_values: list[dict[str, Any]] = []
        was_training = model.student.training
        model.student.eval()
        generator = torch.Generator().manual_seed(self.seed)
        for scan_index, row in enumerate(self.rows):
            location = self.locations[row["sample_id"]]
            image_np, body_np, _ = read_record(
                self.stage4_root / location["shard_path"],
                int(location["byte_offset"]),
                int(location["byte_length"]),
            )
            image = torch.from_numpy(image_np).to(device)
            body = torch.from_numpy(body_np).to(device)
            image, body, starts = cap_to_patch_window(
                image,
                body,
                patch_size_zyx=self.patch_size_zyx,
                max_patches_per_axis=self.maximum_patch_grid,
                random_window=False,
            )
            prepared = prepare_volume(
                image,
                body,
                training=False,
                require_cuda=device.type == "cuda",
                patch_size_zyx=self.patch_size_zyx,
                spacing_zyx=self.spacing_zyx,
                max_patches_per_axis=self.maximum_patch_grid,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                patches = model.student.embed([prepared])
                encoded = model.student.encode(patches).to(torch.float32)
            scan_values.append(
                {
                    "sample_id": row["sample_id"],
                    "dataset": row["dataset"],
                    "embedding": encoded.mean(dim=0).cpu(),
                    "abnormality_labels": row.get("abnormality_labels"),
                }
            )
            if row.get("probe_label_offset") is None:
                continue
            organ_np = read_probe_labels(
                self.label_path, int(row["probe_label_offset"])
            )
            slices = tuple(
                slice(int(start), int(start) + int(size))
                for start, size in zip(starts, image.shape)
            )
            organ = torch.from_numpy(organ_np[slices]).to(device)
            token_labels = _patch_majority(organ, self.patch_size_zyx)[prepared.keep]
            organ_ids = _stratified_token_ids(
                token_labels, self.tokens_per_scan, generator
            )
            device_ids = organ_ids.to(encoded.device)
            features.append(encoded[device_ids].cpu())
            labels.append((token_labels[device_ids] - 1).cpu())
            is_test = (
                int.from_bytes(
                    hashlib.sha256(row["sample_id"].encode()).digest()[:8], "little"
                )
                % 5
                == 0
            )
            split.append(torch.full((organ_ids.numel(),), is_test, dtype=torch.bool))
        model.student.train(was_training)
        return torch.cat(features), torch.cat(labels), torch.cat(split), scan_values

    def _organ_probe(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        is_test: torch.Tensor,
        device: torch.device,
    ) -> dict[str, Any]:
        train_x, train_y = features[~is_test].to(device), labels[~is_test].to(device)
        test_x, test_y = features[is_test].to(device), labels[is_test].to(device)
        classes = len(self.organ_names)
        counts = torch.bincount(train_y, minlength=classes).clamp_min(1)
        weights = counts.sum() / (classes * counts)
        cuda_devices = [torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(self.seed)
            classifier = nn.Linear(features.shape[1], classes).to(device)
            optimizer = torch.optim.AdamW(
                classifier.parameters(), lr=3e-3, weight_decay=1e-4
            )
            batch_generator = torch.Generator(device=device).manual_seed(self.seed + 1)
            for _ in range(self.linear_steps):
                ids = torch.randint(
                    train_x.shape[0],
                    (min(4096, train_x.shape[0]),),
                    generator=batch_generator,
                    device=device,
                )
                loss = F.cross_entropy(
                    classifier(train_x[ids]), train_y[ids], weight=weights
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            prediction = classifier(test_x).argmax(dim=1)
        recalls = {}
        for class_id, name in enumerate(self.organ_names):
            selected = test_y == class_id
            recalls[name] = (
                float((prediction[selected] == class_id).to(torch.float32).mean().cpu())
                if selected.any()
                else float("nan")
            )
        valid = [value for value in recalls.values() if np.isfinite(value)]
        return {
            "balanced_accuracy": float(np.mean(valid)),
            "per_organ_recall": recalls,
            "train_tokens": int(train_y.numel()),
            "test_tokens": int(test_y.numel()),
        }

    @staticmethod
    def _abnormality_probe(scan_values: list[dict[str, Any]]) -> dict[str, Any]:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, roc_auc_score
        from sklearn.preprocessing import StandardScaler

        ct = [
            value
            for value in scan_values
            if value["dataset"] == "ct_rate" and value["abnormality_labels"] is not None
        ]
        # Five-fold cross-validation needs a usable cohort. A subset-staged cache
        # may hold only a handful of labelled CT-RATE scans, and this probe is a
        # diagnostic, so report that it was skipped rather than failing the run
        # from rank 0 while every other rank waits in a collective.
        if len(ct) < 32:
            return {"skipped": True, "scans": len(ct)}
        x = np.stack([value["embedding"].numpy() for value in ct])
        y = np.asarray([value["abnormality_labels"] for value in ct], dtype=np.int64)
        fold = np.arange(len(ct)) % 5
        probabilities = np.full(y.shape, np.nan, dtype=np.float64)
        for held_out in range(5):
            train, test = fold != held_out, fold == held_out
            scaler = StandardScaler().fit(x[train])
            train_x, test_x = scaler.transform(x[train]), scaler.transform(x[test])
            for label in range(y.shape[1]):
                if np.unique(y[train, label]).size < 2:
                    continue
                classifier = LogisticRegression(
                    max_iter=300, class_weight="balanced", random_state=20260729
                )
                classifier.fit(train_x, y[train, label])
                probabilities[test, label] = classifier.predict_proba(test_x)[:, 1]
        auroc, auprc = [], []
        for label in range(y.shape[1]):
            valid = np.isfinite(probabilities[:, label])
            if np.unique(y[valid, label]).size < 2:
                continue
            auroc.append(roc_auc_score(y[valid, label], probabilities[valid, label]))
            auprc.append(
                average_precision_score(y[valid, label], probabilities[valid, label])
            )
        return {
            "macro_auroc": float(np.mean(auroc)),
            "macro_auprc": float(np.mean(auprc)),
            "scans": len(ct),
            "valid_labels": len(auroc),
        }

    def run(
        self, model: CTJEPA, device: torch.device, *, secondary: bool
    ) -> dict[str, Any]:
        features, labels, is_test, scan_values = self._features(model, device)
        result: dict[str, Any] = {
            "organ": self._organ_probe(features, labels, is_test, device)
        }
        if secondary:
            result["ct_rate_abnormality"] = self._abnormality_probe(scan_values)
        return result
