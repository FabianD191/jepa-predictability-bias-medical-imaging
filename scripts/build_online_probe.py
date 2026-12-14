#!/usr/bin/env python3
"""Build the fixed, group-safe SSL-validation online-probe label cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import zstandard as zstd
from ctjepa.cli.cache import expected_crop_geometry, spacing_xyz_to_zyx
from ctjepa.data.split_policy import split_plan_info
from ctjepa.data.stage3 import Stage3Corpus
from ctjepa.data.transforms import resampled_shape
from ctjepa.evaluation.runtime import configured_path

STAGE3 = configured_path("CTJEPA_CANONICAL_ROOT", "data/canonical")
STAGE4 = configured_path("CTJEPA_MODEL_CACHE", "data/model-cache")
SCHEMAS = configured_path("CTJEPA_ANNOTATION_SCHEMA_ROOT", "configs/annotations")
CT_LABELS = configured_path(
    "CTJEPA_CT_RATE_LABELS_TRAIN", "data/labels/ct-rate-train.csv"
)
CT_LABELS_VALID = configured_path(
    "CTJEPA_CT_RATE_LABELS_VALID", "data/labels/ct-rate-valid.csv"
)
OUTPUT = configured_path("CTJEPA_ONLINE_PROBE_ROOT", "data/online-probe")
REPORT = Path("results/online-probe-cache.json")
SEED = 20260729
DATASETS = ("abdomen_atlas_mini", "ct_rate", "merlin", "nlst")
ORGANS = (
    "liver",
    "spleen",
    "kidney_left",
    "kidney_right",
    "pancreas",
    "stomach",
    "aorta",
    "lung_left",
    "lung_right",
    "adrenal_gland_left",
    "adrenal_gland_right",
    "colon",
    "duodenum",
    "esophagus",
    "bladder",
)
ALIASES = {
    "bladder": {"bladder", "urinary_bladder"},
    "lung_left": {"lung_left", "lung_upper_lobe_left", "lung_lower_lobe_left"},
    "lung_right": {
        "lung_right",
        "lung_upper_lobe_right",
        "lung_middle_lobe_right",
        "lung_lower_lobe_right",
    },
}
PREFIX = struct.Struct("<QQQ")
PROBE_METADATA_KEY = b"ctjepa_online_probe"


def stable_key(sample_id: str) -> bytes:
    return hashlib.sha256(f"{SEED}\0{sample_id}".encode()).digest()


def normalise_source_map(array: np.ndarray, schema: dict[str, Any]) -> np.ndarray:
    output = np.zeros(array.shape[-3:], dtype=np.uint8)
    representation = schema["representation"]
    if representation == "dense_multilabel":
        labels = {int(key): value for key, value in schema["labels"].items()}
        for class_id, organ in enumerate(ORGANS, start=1):
            aliases = ALIASES.get(organ, {organ})
            source_ids = [label for label, name in labels.items() if name in aliases]
            if source_ids:
                output[np.isin(array, source_ids)] = class_id
    elif representation == "bitpacked_multilabel":
        structures = {
            value["name"]: int(value["bit_index"]) for value in schema["structures"]
        }
        for class_id, organ in enumerate(ORGANS, start=1):
            aliases = ALIASES.get(organ, {organ})
            bits = [structures[name] for name in aliases if name in structures]
            mask = np.zeros(output.shape, dtype=bool)
            for bit in bits:
                mask |= (array[bit // 8] & (1 << (bit % 8))) != 0
            output[(output == 0) & mask] = class_id
    else:
        raise ValueError(f"unsupported annotation representation {representation}")
    return output


def resample_crop(
    labels: np.ndarray,
    row: dict[str, Any],
    target_spacing_zyx: tuple[float, float, float],
) -> np.ndarray:
    target_shape = resampled_shape(labels.shape, target_spacing_zyx=target_spacing_zyx)
    tensor = torch.from_numpy(np.ascontiguousarray(labels))[None, None].to(
        torch.float32
    )
    with torch.no_grad():
        resized = (
            F.interpolate(tensor, size=target_shape, mode="nearest")[0, 0]
            .to(torch.uint8)
            .numpy()
        )
    _, bbox, _ = expected_crop_geometry(row, target_spacing_zyx)
    slices = tuple(slice(bbox[axis], bbox[axis + 3]) for axis in range(3))
    return np.ascontiguousarray(resized[slices])


def load_ct_labels(path: Path) -> tuple[list[str], dict[str, list[int]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        names = [name for name in (reader.fieldnames or []) if name != "VolumeName"]
        values = {
            str(row["VolumeName"]): [int(float(row[name])) for name in names]
            for row in reader
        }
    return names, values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage3-root", type=Path, default=STAGE3)
    parser.add_argument("--stage4-root", type=Path, default=STAGE4)
    parser.add_argument("--schemas", type=Path, default=SCHEMAS)
    parser.add_argument("--ct-labels", type=Path, default=CT_LABELS)
    parser.add_argument("--ct-labels-valid", type=Path, default=CT_LABELS_VALID)
    parser.add_argument(
        "--plan",
        type=Path,
        help="when supplied, select only corrected_pretrain=false records",
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--per-dataset", type=int, default=64)
    parser.add_argument(
        "--target-spacing-xyz",
        type=float,
        nargs=3,
        default=(1.0, 1.0, 1.5),
        metavar=("X", "Y", "Z"),
    )
    args = parser.parse_args()
    target_spacing_xyz = tuple(float(value) for value in args.target_spacing_xyz)
    target_spacing_zyx = spacing_xyz_to_zyx(target_spacing_xyz)

    manifest_columns = [
        "sample_id",
        "dataset",
        "qc_status",
        "ssl_split",
        "split_group_id",
        "scan_id",
        "reconstruction_id",
        "publisher_split",
        "source_split",
        "annotation_schema_id",
        "has_seg_mask",
        "array_shape_zyx",
        "body_bbox_zyx_exclusive",
    ]
    rows = pq.read_table(
        args.stage3_root / "manifest.parquet", columns=manifest_columns
    ).to_pylist()
    membership = None
    split_info = None
    if args.plan is not None:
        split_info = split_plan_info(args.plan)
        membership = {
            row["sample_id"]: bool(row["corrected_pretrain"])
            for row in pq.read_table(
                args.plan, columns=["sample_id", "corrected_pretrain"]
            ).to_pylist()
        }
    candidates = [
        row
        for row in rows
        if row["qc_status"] == "included"
        and (
            not membership[row["sample_id"]]
            if membership is not None
            else str(row["ssl_split"]).casefold() == "val"
        )
    ]
    label_names, ct_labels = load_ct_labels(args.ct_labels)
    if membership is not None:
        valid_label_names, valid_ct_labels = load_ct_labels(args.ct_labels_valid)
        if valid_label_names != label_names:
            raise RuntimeError("CT-RATE train and validation label columns differ")
        ct_labels = {**ct_labels, **valid_ct_labels}
    chosen: list[dict[str, Any]] = []
    for dataset in DATASETS:
        dataset_rows = sorted(
            (row for row in candidates if row["dataset"] == dataset),
            key=lambda row: stable_key(row["sample_id"]),
        )
        seen_groups: set[str] = set()
        seen_acquisitions: set[str] = set()
        selected = []
        for row in dataset_rows:
            group = str(row["split_group_id"])
            acquisition = str(
                row["scan_id"] if dataset == "ct_rate" else row["sample_id"]
            )
            if group in seen_groups or acquisition in seen_acquisitions:
                continue
            if dataset != "nlst" and not row["has_seg_mask"]:
                continue
            row = dict(row)
            row["abnormality_labels"] = None
            if dataset == "ct_rate":
                volume_name = f"{row['scan_id']}_{row['reconstruction_id']}.nii.gz"
                if volume_name not in ct_labels:
                    continue
                row["abnormality_labels"] = ct_labels[volume_name]
            selected.append(row)
            seen_groups.add(group)
            seen_acquisitions.add(acquisition)
            if len(selected) == args.per_dataset:
                break
        if len(selected) != args.per_dataset:
            raise RuntimeError(f"only {len(selected)} eligible {dataset} probe scans")
        chosen.extend(selected)

    if len({row["split_group_id"] for row in chosen}) != len(chosen):
        raise RuntimeError("probe selection is not group-safe")
    if membership is None and any(
        str(row["ssl_split"]).casefold() != "val" for row in chosen
    ):
        raise RuntimeError("probe selection escaped ssl_split=val")
    if membership is not None and any(membership[row["sample_id"]] for row in chosen):
        raise RuntimeError("probe selection intersects SSL pretraining")

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    corpus = Stage3Corpus(args.stage3_root)
    annotated = [row for row in chosen if row["has_seg_mask"]]
    entries = corpus.entries([row["sample_id"] for row in annotated], ["seg"])
    stage4_shapes = {
        row["sample_id"]: tuple(int(value) for value in row["shape_zyx"])
        for row in pq.read_table(
            args.stage4_root / "index.parquet", columns=["sample_id", "shape_zyx"]
        ).to_pylist()
        if row["sample_id"] in {value["sample_id"] for value in annotated}
    }
    schema_cache = {
        path.stem: json.loads(path.read_text()) for path in args.schemas.glob("*.json")
    }
    output_rows = []
    voxel_counts: Counter[str] = Counter()
    binary = args.output_root / "organ-labels.bin"
    compressor = zstd.ZstdCompressor(level=3)
    with binary.open("wb") as handle:
        for index, row in enumerate(annotated):
            seg = corpus.read_array(entries[(row["sample_id"], "seg")])
            organ = normalise_source_map(
                seg, schema_cache[str(row["annotation_schema_id"])]
            )
            organ = resample_crop(organ, row, target_spacing_zyx)
            if organ.shape != stage4_shapes[row["sample_id"]]:
                raise RuntimeError(
                    f"probe geometry mismatch for {row['sample_id']}: {organ.shape} != {stage4_shapes[row['sample_id']]}"
                )
            payload = compressor.compress(organ.tobytes(order="C"))
            header = json.dumps(
                {"sample_id": row["sample_id"], "shape_zyx": list(organ.shape)},
                sort_keys=True,
            ).encode()
            offset = handle.tell()
            handle.write(PREFIX.pack(len(header), len(payload), organ.size))
            handle.write(header)
            handle.write(payload)
            output_rows.append(
                {
                    **row,
                    "probe_label_offset": offset,
                    "probe_label_length": PREFIX.size + len(header) + len(payload),
                    "probe_shape_zyx": list(organ.shape),
                }
            )
            counts = np.bincount(organ.reshape(-1), minlength=len(ORGANS) + 1)
            for class_id, count in enumerate(counts):
                voxel_counts[
                    "background" if class_id == 0 else ORGANS[class_id - 1]
                ] += int(count)
            if (index + 1) % 8 == 0:
                print(f"built {index + 1}/{len(annotated)}", flush=True)

    selected_rows = []
    by_id = {row["sample_id"]: row for row in output_rows}
    for row in chosen:
        selected_rows.append(by_id.get(row["sample_id"], row))
    probe_metadata = {
        "format": "ctjepa-online-probe-v1",
        "split_policy_id": (
            split_info["split_policy_id"] if split_info is not None else "manuscript_v1"
        ),
        "split_membership_digest": (
            split_info["split_membership_digest"] if split_info is not None else None
        ),
        "sampling_metadata": str(args.plan) if args.plan is not None else None,
    }
    probe_table = pa.Table.from_pylist(selected_rows).replace_schema_metadata(
        {PROBE_METADATA_KEY: json.dumps(probe_metadata, sort_keys=True).encode()}
    )
    pq.write_table(
        probe_table,
        args.output_root / "probe_manifest.parquet",
        compression="zstd",
    )
    report = {
        "status": "passed",
        "seed": SEED,
        "selection": (
            "corrected_pretrain=false in supplied policy sidecar, deterministic, "
            "group-safe, 64 per dataset"
            if membership is not None
            else "fixed ssl_split=val, deterministic, group-safe, 64 per dataset"
        ),
        "sampling_metadata": str(args.plan) if args.plan is not None else None,
        "split_policy_id": probe_metadata["split_policy_id"],
        "split_membership_digest": probe_metadata["split_membership_digest"],
        "total_scans": len(chosen),
        "annotated_scans": len(annotated),
        "target_spacing_xyz": list(target_spacing_xyz),
        "stage4_root": str(args.stage4_root),
        "by_dataset": dict(Counter(row["dataset"] for row in chosen)),
        "unique_split_groups": len({row["split_group_id"] for row in chosen}),
        "organ_classes": list(ORGANS),
        "organ_voxel_counts": dict(voxel_counts),
        "ct_abnormality_labels": label_names,
        "publisher_validation_rows": sum(
            str(row["publisher_split"]).casefold() != "train"
            for row in chosen
            if row["dataset"] == "ct_rate"
        ),
        "paths": {
            "manifest": str(args.output_root / "probe_manifest.parquet"),
            "labels": str(binary),
        },
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(args.report)


if __name__ == "__main__":
    main()
