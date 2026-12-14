"""Prepare source CTs and finalize their canonical/model caches.

A JSONL source manifest supplies local paths and dataset identities. Work can be
partitioned across machines with --part/--parts. Finalization checks the entire
cohort before making a training index available.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ctjepa.data.split_policy import membership_digest
from ctjepa.data.stage4 import encode_record

from .codec import encode_array, encode_json
from .inputs import body_crop, prepare_source


def identifier_hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def manuscript_membership() -> dict[str, bool]:
    with gzip.open(Path(__file__).with_name("cohort.jsonl.gz"), "rt") as handle:
        return {row[0]: bool(row[1]) for row in map(json.loads, handle)}


def manuscript_schedule():
    """Logical source order and storage group, independent of physical cache files."""
    with gzip.open(Path(__file__).with_name("cohort.jsonl.gz"), "rt") as handle:
        return {row[0]: (row[2], row[3]) for row in map(json.loads, handle)}


def _write_table(path, rows, metadata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    table = pa.Table.from_pylist([{key: row.get(key) for key in keys} for row in rows])
    if metadata is not None:
        table = table.replace_schema_metadata(
            {b"ctjepa_stage4_plan": json.dumps(metadata).encode()}
        )
    temporary = path.with_suffix(".partial")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)


def read_manifest(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample_id in source manifest")
    return rows


def prepare(args):
    if not 0 <= args.part < args.parts:
        raise ValueError("Require 0 <= part < parts")
    all_rows = read_manifest(args.manifest)
    cohort = manuscript_membership() if args.cohort == "manuscript" else None
    rows = [
        row
        for row in all_rows
        if cohort is None or identifier_hash(row["sample_id"]) in cohort
    ]
    rows.sort(key=lambda row: identifier_hash(row["sample_id"]))
    rows = rows[args.part :: args.parts]
    fragment = args.output_root / "parts" / f"part-{args.part:05d}.json"
    signature = {
        "source_manifest_sha256": hashlib.sha256(
            args.manifest.read_bytes()
        ).hexdigest(),
        "parts": args.parts,
        "cohort": args.cohort,
    }
    if fragment.exists():
        if json.loads(fragment.read_text())["signature"] != signature:
            raise RuntimeError("Existing part belongs to another manifest or partition")
        print(f"Already complete: {fragment}")
        return
    canonical = args.output_root / "canonical"
    stage4 = args.output_root / "model-cache"
    canonical.mkdir(parents=True, exist_ok=True)
    stage4.mkdir(parents=True, exist_ok=True)
    fragment.parent.mkdir(parents=True, exist_ok=True)
    manifest_rows, entries, cache_rows = [], [], []
    tar_path = canonical / f"part-{args.part:05d}.tar"
    bin_path = stage4 / f"part-{args.part:05d}.bin"
    with (
        tarfile.open(tar_path.with_suffix(".partial"), "w") as archive,
        bin_path.with_suffix(".partial").open("wb") as cache,
    ):
        for number, row in enumerate(rows):
            sample = prepare_source(row, args.source_root)
            metadata = sample.manifest_row
            if metadata["qc_status"] != "included":
                if cohort is not None:
                    raise RuntimeError(
                        f"Manuscript cohort scan failed QC: {row['sample_id']}: {metadata['qc_flags']}"
                    )
                manifest_rows.append(metadata)
                continue
            # Standalone zstd arrays inside an indexed uncompressed tar.
            components = {
                "img": encode_array(sample.image_zyx, 6),
                "body": encode_array(sample.body_zyx, 6),
                "meta": encode_json(sample.sidecar),
            }
            if sample.annotation_zyx is not None:
                components["seg"] = encode_array(sample.annotation_zyx, 6)
                components["segmeta"] = encode_json(
                    {
                        "schema_id": metadata["annotation_schema_id"],
                        "representation": metadata["annotation_representation"],
                        "array_axis_order": metadata["annotation_array_axis_order"],
                    }
                )
            for component, (payload, info) in components.items():
                name = f"{identifier_hash(row['sample_id'])}/{component}"
                member = tarfile.TarInfo(name)
                member.size = len(payload)
                offset = archive.offset + 512
                archive.addfile(member, io.BytesIO(payload))
                entries.append(
                    {
                        "sample_id": row["sample_id"],
                        "component": component,
                        "shard_path": tar_path.name,
                        "member_name": name,
                        "byte_offset": offset,
                        "byte_length": len(payload),
                        "payload_sha256": info["payload_sha256"],
                        "uncompressed_length": info["uncompressed_length"],
                    }
                )
            image, body, bbox = body_crop(
                sample.image_zyx, sample.body_zyx, metadata["body_bbox_zyx_exclusive"]
            )
            header = {
                key: metadata.get(key)
                for key in (
                    "sample_id",
                    "dataset",
                    "patient_id_global",
                    "scan_id",
                    "reconstruction_id",
                    "split_group_id",
                    "ssl_split",
                    "publisher_split",
                    "source_split",
                )
            }
            header.update(
                {
                    "source_array_shape_zyx": list(sample.image_zyx.shape),
                    "source_body_bbox_zyx_exclusive": metadata[
                        "body_bbox_zyx_exclusive"
                    ],
                    "source_spacing_xyz": [1.0, 1.0, 1.5],
                    "spacing_xyz": [1.0, 1.0, 1.5],
                    "resampled_full_shape_zyx": list(sample.image_zyx.shape),
                    "crop_bbox_zyx_exclusive_on_resampled_grid": bbox,
                    "geometry_transform": "native_body_bbox_crop_no_resampling",
                    "padding_zyx": [[0, 0], [0, 0], [0, 0]],
                }
            )
            payload = encode_record(image, body, header)
            offset = cache.tell()
            cache.write(payload)
            cache_rows.append(
                {
                    **header,
                    "shard_path": bin_path.name,
                    "byte_offset": offset,
                    "byte_length": len(payload),
                    "shape_zyx": list(image.shape),
                    "image_nbytes": image.nbytes,
                    "body_packed_nbytes": (body.size + 7) // 8,
                }
            )
            metadata["primary_shard_path"] = tar_path.name
            metadata["primary_member_key"] = identifier_hash(row["sample_id"])
            if sample.annotation_zyx is not None:
                metadata["annotation_shard_path"] = tar_path.name
                metadata["annotation_member_key"] = identifier_hash(row["sample_id"])
            manifest_rows.append(metadata)
            print(
                json.dumps(
                    {
                        "completed": number + 1,
                        "total": len(rows),
                        "sample_id": row["sample_id"],
                    }
                ),
                flush=True,
            )
    tar_path.with_suffix(".partial").replace(tar_path)
    bin_path.with_suffix(".partial").replace(bin_path)
    # Each worker commits a self-contained fragment; no shared metadata writes.
    prefix = fragment.with_suffix("")
    _write_table(prefix.with_suffix(".manifest.parquet"), manifest_rows)
    _write_table(prefix.with_suffix(".components.parquet"), entries)
    _write_table(prefix.with_suffix(".cache.parquet"), cache_rows)
    temporary = fragment.with_suffix(".partial")
    temporary.write_text(json.dumps({"signature": signature, "rows": len(rows)}))
    temporary.replace(fragment)


def finalize(args):
    fragments = sorted((args.output_root / "parts").glob("part-*.json"))
    if not fragments:
        raise ValueError("No completed preprocessing parts")
    signatures = [json.loads(path.read_text())["signature"] for path in fragments]
    if (
        any(s != signatures[0] for s in signatures)
        or len(fragments) != signatures[0]["parts"]
    ):
        raise RuntimeError("Missing parts or inconsistent input manifests")

    def read(kind):
        return [
            row
            for path in fragments
            for row in pq.read_table(path.with_suffix(f".{kind}.parquet")).to_pylist()
        ]

    manifest, entries, index = read("manifest"), read("components"), read("cache")
    included = [row for row in manifest if row["qc_status"] == "included"]
    ids = [row["sample_id"] for row in included]
    if not ids or len(ids) != len(set(ids)):
        raise RuntimeError("Empty cohort or duplicate completed scan")

    def is_eval(value):
        return any(
            marker in str(value or "").casefold() for marker in ("val", "test", "eval")
        )

    veto = {
        row["split_group_id"]
        for row in included
        if is_eval(row["publisher_split"]) or is_eval(row.get("source_split"))
    }
    for row in included:
        row["corrected_pretrain"] = (
            row["ssl_split"] == "train" and row["split_group_id"] not in veto
        )
    if signatures[0]["cohort"] == "manuscript":
        expected = manuscript_membership()
        actual = {
            identifier_hash(row["sample_id"]): row["corrected_pretrain"]
            for row in included
        }
        if actual != expected:
            raise RuntimeError(
                f"Manuscript membership mismatch: {len(actual)} scans; expected {len(expected)}. Check source availability and publisher split metadata."
            )
    if signatures[0]["cohort"] == "manuscript":
        schedule = manuscript_schedule()
        for row in included:
            row["schedule_order"], row["schedule_shard"] = schedule[
                identifier_hash(row["sample_id"])
            ]
        included.sort(key=lambda row: row["schedule_order"])
    by_id = {row["sample_id"]: row for row in included}
    for row in index:
        row["corrected_pretrain"] = by_id[row["sample_id"]]["corrected_pretrain"]
    if set(by_id) != {row["sample_id"] for row in index}:
        raise RuntimeError("Canonical/model-cache coverage mismatch")
    metadata = {
        "format": "ctjepa-stage4-plan-v1",
        "split_policy_id": "manuscript_v1",
        "split_membership_digest": membership_digest(included),
        "target_spacing_xyz": [1.0, 1.0, 1.5],
        "transform": "native_body_bbox_crop_no_resampling",
        "record_count": len(included),
        "cohort": signatures[0]["cohort"],
    }
    _write_table(args.output_root / "canonical/manifest.parquet", manifest)
    _write_table(args.output_root / "canonical/shard_index.parquet", entries)
    _write_table(args.output_root / "model-cache/index.parquet", index)
    # Carry all canonical fields needed by downstream metadata and spatial joins.
    for row in included:
        row["source_array_shape_zyx"] = row["array_shape_zyx"]
        row["source_body_bbox_zyx_exclusive"] = row["body_bbox_zyx_exclusive"]
        row["source_spacing_xyz"] = row["canonical_spacing_xyz"]
        row["evaluation_roles"] = []
    _write_table(args.output_root / "sampling-metadata.parquet", included, metadata)
    report = {
        **metadata,
        "records_by_dataset": dict(Counter(r["dataset"] for r in included)),
        "pretraining_by_dataset": dict(
            Counter(r["dataset"] for r in included if r["corrected_pretrain"])
        ),
    }
    (args.output_root / "preprocessing-report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


def prepare_all(args):
    """Prepare every partition, then validate the cohort and publish its indexes."""
    if args.parts < 1:
        raise ValueError("Require parts >= 1")
    for part in range(args.parts):
        partition = argparse.Namespace(**vars(args))
        partition.part = part
        prepare(partition)
    finalize(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    complete = commands.add_parser("all", help="Prepare all data and finalize indexes")
    run = commands.add_parser("run", help="Convert a source-manifest partition")
    for command in (complete, run):
        command.add_argument("manifest", type=Path)
        command.add_argument("--source-root", type=Path, default=Path("."))
        command.add_argument("--output-root", type=Path, default=Path("data"))
        command.add_argument(
            "--cohort", choices=("manuscript", "custom"), default="manuscript"
        )
        command.add_argument(
            "--parts", type=int, default=256 if command is complete else 1
        )
    run.add_argument("--part", type=int, default=0)
    final = commands.add_parser(
        "finalize", help="Validate coverage and publish cache indexes"
    )
    final.add_argument("--output-root", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    {"all": prepare_all, "run": prepare, "finalize": finalize}[args.command](args)


if __name__ == "__main__":
    main()
