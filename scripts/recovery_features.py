#!/usr/bin/env python3
"""Broad E4 feature extraction; legacy positives and extra-token IDs stay explicit."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import asdict

import numpy as np
import pyarrow.parquet as pq
import torch
from ctjepa.data.gpu_transforms import stack_prepared_channels
from ctjepa.evaluation.e3_replay import replay_preprocessing, stable_seed, token_counts
from ctjepa.evaluation.masked_audit import (
    TeacherCache,
    cache_teacher,
    forward_with_masks,
)
from ctjepa.masks.sampler import MaskSampler, MaskSamplerConfig
from ctjepa.models.patch_embed import packed_geometry

from scripts.exposure_replay import (
    STAGE3,
    STAGE4,
    _atlas_supports,
    _read_stage4,
    _regions_for_scan,
    _stage4_lookup,
)
from scripts.recovery_extract_helpers import _anatomy_masks, _nearest_context_mm
from scripts.recovery_helpers import (
    CATEGORIES,
    CONTRACT,
    FORMAT,
    OUTPUT,
    PARTS,
    Path,
    atomic_json,
    eligible,
    read_rows,
    record,
    require,
    sha,
    validate_empty_scan,
    verify,
    verify_execution,
    write_rows,
)
from scripts.replay_helpers import _load_model


def extra_tokens(labels, claimed, dataset, sample_id):
    others = [i for i, label in enumerate(labels) if label > 0 and i not in claimed]
    if len(others) <= 48:
        return others
    buckets = defaultdict(list)
    for i in others:
        buckets[int(labels[i])].append(i)
    generator = np.random.default_rng(
        stable_seed("ctjepa-v2-r1-tokens", f"{dataset}:{sample_id}") % 2**32
    )
    order, chosen = sorted(buckets), []
    while len(chosen) < 48 and any(buckets[k] for k in order):
        for k in order:
            if buckets[k] and len(chosen) < 48:
                chosen.append(buckets[k].pop(int(generator.integers(len(buckets[k])))))
    return chosen


def run(args):
    started = time.monotonic()
    contract = json.loads(CONTRACT.read_text())
    require(contract["format"] == FORMAT, "Wrong E4 contract")
    execution_sha = verify_execution(contract)
    ds = args.dataset
    shard = contract["datasets"][ds]["shards"][str(args.shard_id)]
    verify(list(shard["inputs"].values()))
    contract_sha = sha(CONTRACT)
    part = f"part-{args.shard_id:04d}.parquet"
    outputs = {
        role: OUTPUT / role / ds / "parts" / part
        for role in ("tokens", "predictions", "scans")
    }
    receipt = OUTPUT / "receipts" / ds / f"part-{args.shard_id:04d}.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        require(
            saved["contract_sha256"] == contract_sha,
            "Existing receipt contract mismatch",
        )
        verify(saved["outputs"])
        print(
            json.dumps(
                {"status": "already_complete", "dataset": ds, "shard": args.shard_id}
            ),
            flush=True,
        )
        return
    # Incomplete, receipt-less parts from interruption are safely replaced atomically.
    source_scans = {
        r["sample_id"]: r for r in read_rows(shard["inputs"]["scans"]["path"])
    }
    entities = read_rows(shard["inputs"]["entities"]["path"])
    entities_by_scan = defaultdict(list)
    for entity in entities:
        if eligible(entity, ds):
            entities_by_scan[entity["sample_id"]].append(entity)
    pairs = {
        r["entity_id"]: r
        for r in read_rows(shard["inputs"]["regions"]["path"])
        if ds == "atlas" or r.get("has_pu_match")
    }
    rex_override, rex_names = {}, []
    if ds == "rex":
        path = shard["inputs"]["anatomy"]["path"]
        metadata = json.loads(
            pq.ParquetFile(path).schema_arrow.metadata[b"ctjepa_v2_rex_anatomy"]
        )
        rex_names = metadata["class_names"]
        require(len(rex_names) == 13, "ReX must use the manuscript 13-class anatomy")
        rex_override = {
            r["sample_id"]: r
            for r in read_rows(path)
            if r.get("anatomy_crop_rle_values_u8")
        }
    lookup = _stage4_lookup(STAGE4)
    require(
        sha(contract["checkpoint"]["path"]) == contract["checkpoint"]["sha256"],
        "Checkpoint changed",
    )
    device = torch.device("cuda")
    model, resolved = _load_model(Path(contract["checkpoint"]["path"]), device)
    sampler_config = MaskSamplerConfig(**resolved["mask"])
    token_rows, prediction_rows, scan_rows = [], [], []
    names = []
    for sid, expected in shard["scans"].items():
        print(
            json.dumps({"status": "scan_start", "dataset": ds, "sample_id": sid}),
            flush=True,
        )
        scan = source_scans[sid]
        local = entities_by_scan[sid]
        legacy_entities = set(expected["legacy_entities"])
        local_pairs = {eid: pairs[eid] for eid in legacy_entities}
        atlas_support = _atlas_supports([scan], local, STAGE3) if ds == "atlas" else {}
        records, regions, parents = _regions_for_scan(
            ds, scan, local, local_pairs, atlas_support
        )
        if ds == "rex":
            require(sid in rex_override, f"Missing extended anatomy: {sid}")
        anatomy, names = _anatomy_masks(ds, sid, scan, STAGE3, rex_override, rex_names)
        # Union BEFORE affine; nearest-neighbour replay commutes with binary union.
        all_annotation = np.logical_or.reduce(
            [
                regions[i]
                for i, r in enumerate(records)
                if r["region_kind"] == "pathology"
            ]
        )
        # Keep individual legacy masks for exact legacy max-voxel counts. Other
        # positives need only family unions. This bounds GPU annotation memory
        # even for scans with many previously unmatched components.
        compact, channel_for = [], {}
        broad_channels = {}
        for cat in CATEGORIES[ds]:
            indices = [
                i
                for i, r in enumerate(records)
                if r["category"] == cat and r["region_kind"] == "pathology"
            ]
            if indices:
                broad_channels[cat] = len(compact)
                compact.append(np.logical_or.reduce([regions[i] for i in indices]))
        all_channel = len(compact)
        compact.append(all_annotation)
        for i, r in enumerate(records):
            if r["source_entity_id"] in legacy_entities:
                channel_for[i] = len(compact)
                compact.append(regions[i])
            else:
                channel_for[i] = broad_channels.get(r["category"], all_channel)
        regions = np.stack(compact)
        del compact
        supports = np.concatenate((anatomy, parents), axis=0)
        image_np, body_np, _ = _read_stage4(lookup[sid], STAGE4)
        replay = replay_preprocessing(
            torch.as_tensor(image_np, device=device),
            torch.as_tensor(body_np, device=device),
            torch.as_tensor(regions, device=device),
            torch.as_tensor(supports, device=device),
            seed=stable_seed("ctjepa-e3c-crop-v1", ds + ":" + sid),
            include_intensity=True,
        )
        del (
            regions,
            supports,
            anatomy,
            parents,
            atlas_support,
            all_annotation,
            image_np,
            body_np,
        )
        keep = torch.nonzero(replay.prepared.keep, as_tuple=False).flatten()
        grid = replay.prepared.grid_coordinates_zyx[replay.prepared.keep]
        compact_counts = token_counts(replay.regions)[:, keep].cpu().numpy()
        counts = np.stack(
            [compact_counts[channel_for[i]] for i in range(len(records))]
            + [compact_counts[all_channel]]
        )
        del compact_counts
        support_counts = token_counts(replay.supports)[:, keep].cpu().numpy()
        organ_counts, parent_counts = (
            support_counts[: len(names)],
            support_counts[len(names) :],
        )
        labels = np.where(organ_counts.sum(0) > 0, organ_counts.argmax(0) + 1, 0)
        occupancy = (
            replay.prepared.occupancy[replay.prepared.keep].float().cpu().numpy()
        )
        coords = grid.float().cpu().numpy()
        n = len(keep)
        fields = {
            k: np.zeros(n, dtype=np.int64)
            for k in (
                "positive_legacy_bits",
                "positive_broad_bits",
                "control_legacy_bits",
                "parent_legacy_bits",
                "parent_broad_bits",
                "pathology_voxels",
                "control_voxels",
            )
        }
        legacy_category = {}
        broad_ids = set(expected["broad_entities"])
        supported_broad, supported_legacy = set(), set()
        for i, record_ in enumerate(records):
            cat = record_["category"]
            eid = record_["source_entity_id"]
            positive = record_["region_kind"] == "pathology"
            mass = counts[i]
            if cat not in CATEGORIES[ds]:
                continue
            bit = 1 << CATEGORIES[ds].index(cat)
            if eid in broad_ids and positive:
                fields["positive_broad_bits"][mass > 0] |= bit
                if record_["support_index"] >= 0:
                    supported_broad.add((bit, record_["support_index"]))
            if eid in legacy_entities:
                fields["positive_legacy_bits" if positive else "control_legacy_bits"][
                    mass > 0
                ] |= bit
                key = "pathology_voxels" if positive else "control_voxels"
                fields[key] = np.maximum(fields[key], mass)
                for token in np.flatnonzero(mass > 0):
                    legacy_category.setdefault(int(token), cat)
                if positive and record_["support_index"] >= 0:
                    supported_legacy.add((bit, record_["support_index"]))
        for scope, supported in [
            ("broad", supported_broad),
            ("legacy", supported_legacy),
        ]:
            for bit, index in supported:
                fields[f"parent_{scope}_bits"][parent_counts[index] > 0] |= bit
        if legacy_entities:
            claimed = set(
                np.flatnonzero(
                    (fields["pathology_voxels"] > 0) | (fields["control_voxels"] > 0)
                )
            )
            extras = set(extra_tokens(labels, claimed, ds, sid))
            legacy = claimed | extras
        else:
            legacy = set()
            extras = set(
                extra_tokens(
                    labels, set(np.flatnonzero(fields["positive_broad_bits"])), ds, sid
                )
            )
        sample = sorted(
            set(legacy)
            | extras
            | set(np.flatnonzero(fields["positive_broad_bits"]))
            | set(np.flatnonzero(fields["parent_broad_bits"]))
        )
        if not sample:
            require(
                not legacy and not legacy_entities,
                "Legacy scan cannot have an empty candidate set",
            )
            sampler = MaskSampler(
                sampler_config, seed=stable_seed("ctjepa-e3c-mask-v1", ds + ":" + sid)
            )
            empty_masks = [sampler.sample_one(grid) for _ in range(8)] if n else []
            mask_rows = [
                {
                    "replay": i,
                    "mode": mask.mode,
                    "visible": len(mask.context_indices),
                    "target": len(mask.target_indices),
                    "context_sha256": __import__("hashlib")
                    .sha256(mask.context_indices.cpu().numpy().astype("<i8").tobytes())
                    .hexdigest(),
                    "target_sha256": __import__("hashlib")
                    .sha256(mask.target_indices.cpu().numpy().astype("<i8").tobytes())
                    .hexdigest(),
                }
                for i, mask in enumerate(empty_masks)
            ]
            empty_row = {
                "sample_id": sid,
                "group_id": expected["group_id"],
                "outer_fold": expected["outer_fold"],
                "status": "no_eligible_tokens_after_replay",
                "legacy_scan": False,
                "retained_body_tokens": n,
                "saved_tokens": 0,
                "prediction_rows": 0,
                "draw_json": json.dumps(asdict(replay.draw)),
                "masks_json": json.dumps(mask_rows),
                "equivalence_json": "{}",
                "parent_names_json": json.dumps(
                    {
                        r["support_index"]: r["support_name"]
                        for r in records
                        if r["support_index"] >= 0
                    }
                ),
                "entities_json": json.dumps(
                    [
                        {
                            k: r[k]
                            for k in (
                                "source_entity_id",
                                "category",
                                "region_kind",
                                "support_name",
                                "support_index",
                            )
                        }
                        for r in records
                    ]
                ),
                "legacy_control_tokens": 0,
                "source_broad_entities": len(broad_ids),
                "source_legacy_entities": 0,
                "empty_evidence_json": json.dumps(
                    {
                        "positive_candidate_tokens": int(
                            np.count_nonzero(fields["positive_broad_bits"])
                        ),
                        "parent_candidate_tokens": int(
                            np.count_nonzero(fields["parent_broad_bits"])
                        ),
                        "anatomy_labelled_tokens": int(np.count_nonzero(labels)),
                        "annotation_voxels_before_affine": int(
                            replay.region_voxels_before_affine[all_channel]
                        ),
                        "annotation_voxels_after_affine": int(
                            replay.region_voxels_after_affine[all_channel]
                        ),
                        "annotation_voxels_after_crop": int(
                            replay.region_voxels_after_crop[all_channel]
                        ),
                        "anatomy_voxels_after_crop": int(
                            replay.supports[: len(names)].sum()
                        ),
                        "parent_voxels_after_crop": int(
                            replay.supports[len(names) :].sum()
                        ),
                    }
                ),
            }
            validate_empty_scan(empty_row)
            scan_rows.append(empty_row)
            print(
                json.dumps(
                    {
                        "status": empty_row["status"],
                        "sample_id": sid,
                        "evidence": json.loads(empty_row["empty_evidence_json"]),
                    }
                ),
                flush=True,
            )
            del replay
            torch.cuda.empty_cache()
            continue
        sample_tensor = torch.as_tensor(sample, device=device, dtype=torch.long)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            teacher = cache_teacher(model, [replay.prepared])
        features = teacher.features.float().cpu().numpy().astype("<f2")
        equivalence = {}
        for token in sample:
            row = {
                "dataset": ds,
                "sample_id": sid,
                "group_id": expected["group_id"],
                "outer_fold": expected["outer_fold"],
                "token": token,
                "organ_label": int(labels[token]),
                "all_pathology_voxels": int(counts[-1, token]),
                "legacy_scan": bool(legacy),
                "legacy_pool": token in legacy,
                "reference_extra": token in extras,
                "category": legacy_category.get(token),
                "occupancy": float(occupancy[token]),
                "position_z": float(coords[token, 0]),
                "position_y": float(coords[token, 1]),
                "position_x": float(coords[token, 2]),
                "parent_overlap_voxels": parent_counts[:, token].tolist(),
                "teacher_feature_f16": features[token].tobytes(),
                **{k: int(v[token]) for k, v in fields.items()},
            }
            token_rows.append(row)
        # Region/support voxel arrays are no longer needed by the model.
        prepared = replay.prepared
        draw = asdict(replay.draw)
        del replay, counts, support_counts, organ_counts
        sampler = MaskSampler(
            sampler_config, seed=stable_seed("ctjepa-e3c-mask-v1", ds + ":" + sid)
        )
        masks = [sampler.sample_one(grid) for _ in range(8)]
        scan_predictions = 0
        mask_rows = []
        for start in range(0, 8, 4):
            batch = masks[start : start + 4]
            prepared_batch = [prepared] * len(batch)
            batch_teacher = TeacherCache(
                geometry=packed_geometry(prepared_batch),
                features=teacher.features.detach().clone().repeat(len(batch), 1),
                channels=stack_prepared_channels(prepared_batch),
            )
            with (
                torch.no_grad(),
                torch.autocast(device_type="cuda", dtype=torch.bfloat16),
            ):
                audit = forward_with_masks(
                    model,
                    prepared_batch,
                    batch,
                    teacher_cache=batch_teacher,
                    foreground_beta=0.1,
                )
            offset = 0
            for local_i, mask in enumerate(batch):
                length = audit.jepa.target_lengths[local_i]
                predictions = (
                    audit.jepa.predictions[offset : offset + length]
                    .float()
                    .cpu()
                    .numpy()
                    .astype("<f2")
                )
                offset += length
                target, context = (
                    mask.target_indices.to(device),
                    mask.context_indices.to(device),
                )
                position = torch.full((n,), -1, device=device, dtype=torch.long)
                position[target] = torch.arange(len(target), device=device)
                selected = sample_tensor[position[sample_tensor] >= 0]
                distance = (
                    _nearest_context_mm(grid.float(), selected, context).cpu().numpy()
                )
                selected_list = selected.tolist()
                indices = position[selected].tolist()
                replay_id = start + local_i
                mask_rows.append(
                    {
                        "replay": replay_id,
                        "mode": mask.mode,
                        "visible": len(context),
                        "target": len(target),
                        "context_sha256": __import__("hashlib")
                        .sha256(context.cpu().numpy().astype("<i8").tobytes())
                        .hexdigest(),
                        "target_sha256": __import__("hashlib")
                        .sha256(target.cpu().numpy().astype("<i8").tobytes())
                        .hexdigest(),
                    }
                )
                for j, token in enumerate(selected_list):
                    row = {
                        "dataset": ds,
                        "sample_id": sid,
                        "outer_fold": expected["outer_fold"],
                        "token": token,
                        "mask_replay": replay_id,
                        "mask_family": mask.mode,
                        "visible_token_budget": len(context),
                        "target_token_budget": len(target),
                        "nearest_visible_mm": float(distance[j]),
                        "predicted_feature_f16": predictions[indices[j]].tobytes(),
                    }
                    key = (token, replay_id)
                    prediction_rows.append(row)
                    scan_predictions += 1
            del audit, batch_teacher
        parent_names = {
            r["support_index"]: r["support_name"]
            for r in records
            if r["support_index"] >= 0
        }
        scan_rows.append(
            {
                "sample_id": sid,
                "group_id": expected["group_id"],
                "outer_fold": expected["outer_fold"],
                "legacy_scan": bool(legacy),
                "retained_body_tokens": n,
                "saved_tokens": len(sample),
                "prediction_rows": scan_predictions,
                "draw_json": json.dumps(draw),
                "masks_json": json.dumps(mask_rows),
                "parent_names_json": json.dumps(parent_names),
                "equivalence_json": json.dumps(equivalence),
                "entities_json": json.dumps(
                    [
                        {
                            k: r[k]
                            for k in (
                                "source_entity_id",
                                "category",
                                "region_kind",
                                "support_name",
                                "support_index",
                            )
                        }
                        for r in records
                    ]
                ),
                "legacy_control_tokens": int(
                    (
                        (fields["control_voxels"] > 0)
                        & (fields["pathology_voxels"] == 0)
                    ).sum()
                ),
                "source_broad_entities": len(broad_ids),
                "source_legacy_entities": len(legacy_entities),
            }
        )
        print(
            json.dumps(
                {
                    "status": "scan_complete",
                    "sample_id": sid,
                    "tokens": len(sample),
                    "predictions": scan_predictions,
                    "equivalence": equivalence,
                }
            ),
            flush=True,
        )
        del prepared, teacher, features
        torch.cuda.empty_cache()
    metadata = {
        "format": FORMAT,
        "contract_sha256": contract_sha,
        "dataset": ds,
        "shard": args.shard_id,
        "organ_names": names,
        "categories": CATEGORIES[ds],
        "mask_replays": 8,
        "scans": len(scan_rows),
        "execution_amendment_sha256": execution_sha,
    }
    for row in scan_rows:
        row.setdefault("status", "extracted")
        row.setdefault("empty_evidence_json", None)
    for role, rows in [
        ("tokens", token_rows),
        ("predictions", prediction_rows),
        ("scans", scan_rows),
    ]:
        write_rows(outputs[role], rows, {**metadata, "role": role})
    atomic_json(
        receipt,
        {
            **metadata,
            "outputs": [record(path) for path in outputs.values()],
            "elapsed_seconds": time.monotonic() - started,
            "token_rows": len(token_rows),
            "prediction_rows": len(prediction_rows),
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        },
    )
    print(json.dumps({"status": "passed", "receipt": str(receipt)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(PARTS))
    parser.add_argument("--shard-id", required=True, type=int)
    run(parser.parse_args())
