#!/usr/bin/env python3
"""E6 final-context interventions and reusable exact activation cache."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ctjepa.evaluation.e3_replay import replay_preprocessing, stable_seed, token_counts
from ctjepa.evaluation.e4_audit import pooled_region_feature
from ctjepa.evaluation.e6_refinement import (
    DONOR_DRAWS,
    MIN_TARGETS,
    REFERENCE_DRAWS,
    build_plan,
    mean_loss,
    sha,
    write_json,
)
from ctjepa.evaluation.masked_audit import cache_teacher, forward_with_masks
from ctjepa.evaluation.spatial_foundation import rle_decode
from ctjepa.masks.sampler import MaskSampler, MaskSamplerConfig
from ctjepa.models.patch_embed import packed_geometry

from scripts.exposure_replay import (
    FOUNDATION,
    REGIONS,
    STAGE3,
    STAGE4,
    _atlas_supports,
    _read_stage4,
    _regions_for_scan,
    _rows,
    _stage4_lookup,
)
from scripts.run_control_robustness_audit import _append_alternatives
from scripts.teacher_features import _load_model

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results/evaluation/interventions"
CONTRACT = ROOT / "analysis_contract.json"
CACHE = Path("data/analysis/interventions")


def verify_contract(path):
    c = json.loads(path.read_text())
    if c["status"] != "frozen":
        raise RuntimeError("unfrozen contract")
    for record in c["bindings"]:
        if sha(record["path"]) != record["sha256"]:
            raise RuntimeError(f"binding changed: {record['path']}")
    return c


def save_table(path, rows, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_e6_refined": json.dumps(metadata, sort_keys=True).encode()}
    )
    temp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temp, compression="zstd", compression_level=6)
    temp.replace(path)


def save_cache(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    torch.save(value, tmp)
    tmp.replace(path)


def prepare_scan(
    model,
    resolved,
    ds,
    scan,
    local,
    all_local,
    matched,
    controls,
    atlas_support,
    lookup,
    contract_sha,
    device,
):
    image, body, _ = _read_stage4(lookup[scan["sample_id"]], STAGE4)
    records, regions, supports = _regions_for_scan(
        ds, scan, local, matched, atlas_support
    )
    records, regions, _, _ = _append_alternatives(ds, records, regions, controls)
    sources = {}
    for i, r in enumerate(records):
        sources.setdefault(r["pair_id"], {})[int(r["control_index"])] = i
    sources = {p: v for p, v in sources.items() if -1 in v and 0 in v}
    union = np.zeros(image.shape, dtype=bool)
    # Include every released annotation in the scan, including findings with no
    # matched control and categories outside the six analyzed families.
    for entity in all_local:
        union |= rle_decode(
            entity["crop_rle_starts_i64"], entity["crop_rle_lengths_i64"], image.shape
        )
    annotation_index = len(regions)
    regions = np.concatenate([regions, union[None]], axis=0)
    # Bound GPU memory for scans with many matched components. Each chunk
    # reuses the exact original RNG seed; assert that the image/crop is identical.
    image_tensor = torch.as_tensor(image, device=device)
    body_tensor = torch.as_tensor(body, device=device)
    support_tensor = torch.as_tensor(supports, device=device)
    count_chunks = []
    replay = None
    for start in range(0, len(regions), 8):
        current = replay_preprocessing(
            image_tensor,
            body_tensor,
            torch.as_tensor(regions[start : start + 8], device=device),
            support_tensor,
            seed=stable_seed("ctjepa-e3c-crop-v1", ds + ":" + scan["sample_id"]),
            include_intensity=True,
        )
        if replay is None:
            replay = current
            keep = torch.nonzero(replay.prepared.keep, as_tuple=False).flatten()
            support_counts = token_counts(replay.supports)[:, keep]
        else:
            assert vars(current.draw) == vars(replay.draw)
            assert torch.equal(current.prepared.channels, replay.prepared.channels)
            assert torch.equal(current.prepared.keep, replay.prepared.keep)
            assert torch.equal(
                current.prepared.coordinates_zyx, replay.prepared.coordinates_zyx
            )
        count_chunks.append(token_counts(current.regions)[:, keep].cpu())
        if current is not replay:
            del current
    counts = torch.cat(count_chunks).to(device)
    del image_tensor, body_tensor, support_tensor
    grid = replay.prepared.grid_coordinates_zyx[replay.prepared.keep]
    sampler = MaskSampler(
        MaskSamplerConfig(**resolved["mask"]),
        seed=stable_seed("ctjepa-e3c-mask-v1", ds + ":" + scan["sample_id"]),
    )
    masks = [sampler.sample_one(grid) for _ in range(64)]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        teacher = cache_teacher(model, [replay.prepared])
        kept_masks = []
        for i, mask in enumerate(masks):
            ctx = mask.context_indices.to(device)
            if not any(
                bool((counts[v[-1], ctx] > 0).any())
                and bool((counts[v[0], ctx] > 0).any())
                for v in sources.values()
            ):
                continue
            out = forward_with_masks(
                model,
                [replay.prepared],
                [mask],
                teacher_cache=teacher,
                foreground_beta=0.1,
            )
            kept_masks.append(
                {
                    "mask_replay": i,
                    "mode": mask.mode,
                    "context": mask.context_indices.cpu(),
                    "target": mask.target_indices.cpu(),
                    "features": out.context_features.detach().cpu(),
                }
            )
            del out
    geometry = packed_geometry([replay.prepared])
    result = {
        "format": "ctjepa-e6-exact-context-cache-v1",
        "contract_sha256": contract_sha,
        "dataset": ds,
        "sample_id": scan["sample_id"],
        "records": records,
        "sources": sources,
        "annotation_index": annotation_index,
        "counts": counts.cpu(),
        "supports": support_counts.cpu(),
        "grid": grid.cpu(),
        "coordinates": geometry.coordinates.cpu(),
        "occupancy": geometry.occupancy.cpu(),
        "teacher": teacher.features.detach().cpu(),
        "masks": kept_masks,
        "annotation_entities": len(all_local),
        "crop_draw": vars(replay.draw),
    }
    del replay, teacher
    torch.cuda.empty_cache()
    return result


def predict_l1(model, contexts, scan, mask, device, batch_size=4, single_arm=False):
    if single_arm:
        batch_size = 1
    from ctjepa.models import vit3d

    coords = scan["coordinates"].to(device)
    occ = scan["occupancy"].to(device)
    ctx = mask["context"].to(device)
    target = mask["target"].to(device)
    teacher = scan["teacher"].to(device)[target]
    n = len(coords)
    output = []
    flash = vit3d.flash_attn_varlen_qkvpacked_func
    try:
        vit3d.flash_attn_varlen_qkvpacked_func = None
        with (
            torch.no_grad(),
            torch.autocast("cuda", enabled=False, dtype=torch.bfloat16),
        ):
            for start in range(0, len(contexts), batch_size):
                chunk = contexts[start : start + batch_size]
                b = len(chunk)
                features = torch.cat([x.float() for x in chunk])
                pred = model.predictor(
                    features,
                    coords.repeat(b, 1),
                    occ.repeat(b),
                    [slice(i * n, (i + 1) * n) for i in range(b)],
                    [ctx] * b,
                    [target] * b,
                    [mask["mode"]] * b,
                )
                assert pred.target_lengths == [len(target)] * b
                errors = (
                    (pred.predictions - teacher.repeat(b, 1)).float().abs().mean(dim=-1)
                )
                output.extend(x.cpu().numpy() for x in errors.reshape(b, len(target)))
    finally:
        vit3d.flash_attn_varlen_qkvpacked_func = flash
    return output


def altered(base, positions, replacement, alpha=1.0):
    ids = torch.as_tensor(positions, device=base.device, dtype=torch.long)
    result = base.clone()
    result[ids] = (base[ids].float() * (1 - alpha) + replacement.float() * alpha).to(
        base.dtype
    )
    delta = result[ids].float() - base[ids].float()
    norms = delta.norm(dim=1)
    return result, {
        "frobenius": float(delta.norm()),
        "rms": float(delta.square().mean().sqrt()),
        "per_token_norms": norms.cpu().tolist(),
        "alpha": float(alpha),
    }


def evaluate_source(
    model,
    scan,
    mask,
    plan,
    roles,
    base_token_loss,
    device,
    directions,
    batch_size,
    numerical=False,
):
    base = mask["features"].to(device)
    donors = torch.as_tensor(plan["donors"], device=device)
    replacement = base[donors].float().mean(dim=0)
    arms = []
    labels = []
    magnitudes = {}

    def add(label, positions, value, alpha=1.0):
        arm, mag = altered(base, positions, value, alpha)
        labels.append(label)
        arms.append(arm)
        magnitudes[label] = mag

    for role, pos in plan["regions"].items():
        add(("mean", role, 0), pos, replacement)
    sizes = sorted({len(p) for p in plan["regions"].values()})
    for k in sizes:
        for draw, perm in enumerate(plan["reference_permutations"]):
            add(("mean_ref", k, draw), perm[:k], replacement)
    for draw, sample in enumerate(plan["donor_samples"]):
        for role in (-1, 0):
            pos = plan["regions"][role]
            k = len(pos)
            value = base[torch.as_tensor(sample[:k], device=device)]
            add(("donor", role, draw), pos, value)
        for k in sorted({len(plan["regions"][r]) for r in (-1, 0)}):
            value = base[torch.as_tensor(sample[:k], device=device)]
            add(("donor_ref", k, draw), plan["reference_permutations"][draw][:k], value)
    common_norm = min(magnitudes[("mean", r, 0)]["frobenius"] for r in (-1, 0))
    for role in (-1, 0):
        for alpha in (0.25, 0.5):
            add((f"dose_{alpha}", role, 0), plan["regions"][role], replacement, alpha)
        norm = magnitudes[("mean", role, 0)]["frobenius"]
        add(
            ("equal_norm", role, 0),
            plan["regions"][role],
            replacement,
            common_norm / max(norm, 1e-12),
        )
    predictions = predict_l1(model, arms, scan, mask, device, batch_size)
    prediction = dict(zip(labels, predictions))
    diagnostics = None
    if numerical:
        check_labels = [
            ("mean", -1, 0),
            ("mean", 0, 0),
            ("mean_ref", len(plan["regions"][-1]), 0),
            ("mean_ref", len(plan["regions"][0]), 0),
        ]
        check_arms = [base] + [arms[labels.index(label)] for label in check_labels]
        same = predict_l1(model, [base, base], scan, mask, device, 2)
        reversed_values = predict_l1(
            model, list(reversed(check_arms)), scan, mask, device, batch_size
        )
        normal = predict_l1(model, check_arms, scan, mask, device, batch_size)
        full = predict_l1(
            model, check_arms, scan, mask, device, batch_size, single_arm=True
        )
        sel = plan["targets"][-1]
        occ = scan["occupancy"].numpy()[mask["target"].numpy()]
        delta_bf = [
            mean_loss(x, occ, sel) - mean_loss(normal[0], occ, sel) for x in normal[1:]
        ]
        delta_fp = [
            mean_loss(x, occ, sel) - mean_loss(full[0], occ, sel) for x in full[1:]
        ]

        def contrast(values, selection_plus, selection_minus):
            return (
                mean_loss(values[1], occ, selection_plus)
                - mean_loss(values[3], occ, selection_plus)
                - mean_loss(values[2], occ, selection_minus)
                + mean_loss(values[4], occ, selection_minus)
            )

        local_bf = contrast(normal, plan["targets"][-1], plan["targets"][0])
        local_fp = contrast(full, plan["targets"][-1], plan["targets"][0])
        shared = np.intersect1d(plan["targets"][-1], plan["targets"][0])
        diagnostics = {
            "identity_max_abs_token_l1": float(np.max(np.abs(same[0] - same[1]))),
            "arm_order_max_abs_token_l1": float(
                max(
                    np.max(np.abs(x - y))
                    for x, y in zip(normal, reversed(reversed_values))
                )
            ),
            "base_batch_max_abs_token_l1": float(
                np.max(np.abs(normal[0] - base_token_loss))
            ),
            "fp32_batched_delta": delta_bf,
            "fp32_single_arm_delta": delta_fp,
            "local_contrast_fp32_batched": local_bf,
            "local_contrast_fp32_single_arm": local_fp,
            "local_contrast_batch_difference": local_bf - local_fp,
            "shared_contrast_fp32_batched": contrast(normal, shared, shared)
            if len(shared) >= 8
            else None,
            "shared_contrast_fp32_single_arm": contrast(full, shared, shared)
            if len(shared) >= 8
            else None,
            "batch_max_abs_delta_difference": float(
                np.max(np.abs(np.asarray(delta_bf) - delta_fp))
            ),
            "parameters_require_grad": any(p.requires_grad for p in model.parameters()),
            "parameter_gradients_present": any(
                p.grad is not None for p in model.parameters()
            ),
        }
        if diagnostics["identity_max_abs_token_l1"] > 1e-7:
            raise RuntimeError("identity intervention changed loss")
        if (
            diagnostics["parameters_require_grad"]
            or diagnostics["parameter_gradients_present"]
        ):
            raise RuntimeError("model not frozen")
    occ = scan["occupancy"].numpy()[mask["target"].numpy()]
    result = []
    record = scan["records"][roles[-1]]
    direction = np.asarray(
        directions[
            f"{scan['dataset']}__{record['category']}__fold_{record['outer_fold']}"
        ],
        dtype=np.float32,
    )
    direction /= np.linalg.norm(direction)
    student = {}
    for role, pos in plan["regions"].items():
        weights = scan["counts"][roles[role], mask["context"]].to(device).float()
        feature = pooled_region_feature(base.float(), weights)
        student[role] = {
            "score": float(feature @ torch.as_tensor(direction, device=device)),
            "pooled_feature_f32": feature.cpu().numpy().astype("<f4").tobytes(),
            "visible_voxels": int(weights.sum()),
        }
    for control in sorted(r for r in plan["regions"] if r >= 0):
        selectors = {"local": (plan["targets"][-1], plan["targets"][control])}
        shared = np.intersect1d(*selectors["local"])
        if len(shared) >= MIN_TARGETS:
            selectors["shared"] = (shared, shared)
        measurements = []

        def emit(variant, draw, lp, lm, rp=None, rm=None):
            for scope, (sp, sm) in selectors.items():
                measurements.append(
                    {
                        "variant": variant,
                        "draw": draw,
                        "target_scope": scope,
                        "base_plus": mean_loss(base_token_loss, occ, sp),
                        "base_minus": mean_loss(base_token_loss, occ, sm),
                        "region_plus": mean_loss(prediction[lp], occ, sp),
                        "region_minus": mean_loss(prediction[lm], occ, sm),
                        "reference_plus": None
                        if rp is None
                        else mean_loss(prediction[rp], occ, sp),
                        "reference_minus": None
                        if rm is None
                        else mean_loss(prediction[rm], occ, sm),
                        "norm_plus": magnitudes[lp]["frobenius"],
                        "norm_minus": magnitudes[lm]["frobenius"],
                        "reference_norm_plus": None
                        if rp is None
                        else magnitudes[rp]["frobenius"],
                        "reference_norm_minus": None
                        if rm is None
                        else magnitudes[rm]["frobenius"],
                        "alpha_plus": magnitudes[lp]["alpha"],
                        "alpha_minus": magnitudes[lm]["alpha"],
                    }
                )

        kp, km = len(plan["regions"][-1]), len(plan["regions"][control])
        for draw in range(REFERENCE_DRAWS):
            emit(
                "mean",
                draw,
                ("mean", -1, 0),
                ("mean", control, 0),
                ("mean_ref", kp, draw),
                ("mean_ref", km, draw),
            )
        if control == 0:
            for draw in range(DONOR_DRAWS):
                emit(
                    "donor",
                    draw,
                    ("donor", -1, draw),
                    ("donor", 0, draw),
                    ("donor_ref", kp, draw),
                    ("donor_ref", km, draw),
                )
            for variant in ("dose_0.25", "dose_0.5", "equal_norm"):
                emit(variant, 0, (variant, -1, 0), (variant, 0, 0))
        ctx = mask["context"].numpy()
        tgt = mask["target"].numpy()
        rp, rm = plan["regions"][-1], plan["regions"][control]
        cp, cm = ctx[rp], ctx[rm]
        event_id = f"{record['pair_id']}:{mask['mask_replay']}:{mask['mode']}:control_{control}"
        result.append(
            {
                "event_id": event_id,
                "dataset": scan["dataset"],
                "sample_id": scan["sample_id"],
                "pair_id": record["pair_id"],
                "source_entity_id": record["source_entity_id"],
                "group_id": record["group_id"],
                "outer_fold": int(record["outer_fold"]),
                "category": record["category"],
                "control_index": control,
                "mask_replay": mask["mask_replay"],
                "mask_family": mask["mode"],
                "student_plus": student[-1]["score"],
                "student_minus": student[control]["score"],
                "student_feature_plus_f32": student[-1]["pooled_feature_f32"],
                "student_feature_minus_f32": student[control]["pooled_feature_f32"],
                "visible_voxels_plus": student[-1]["visible_voxels"],
                "visible_voxels_minus": student[control]["visible_voxels"],
                "region_tokens_plus": cp.tolist(),
                "region_tokens_minus": cm.tolist(),
                "region_token_overlap": int(len(np.intersect1d(cp, cm))),
                "targets_plus": tgt[selectors["local"][0]].tolist(),
                "targets_minus": tgt[selectors["local"][1]].tolist(),
                "targets_shared": tgt[shared].tolist(),
                "donor_tokens": ctx[plan["donors"]].tolist(),
                "reference_pool_tokens": ctx[plan["reference_pool"]].tolist(),
                "reference_tokens_plus": [
                    ctx[p[:kp]].tolist() for p in plan["reference_permutations"]
                ],
                "reference_tokens_minus": [
                    ctx[p[:km]].tolist() for p in plan["reference_permutations"]
                ],
                "empirical_donor_tokens": [
                    ctx[p].tolist() for p in plan["donor_samples"]
                ],
                "mean_replacement_f32": replacement.cpu()
                .numpy()
                .astype("<f4")
                .tobytes(),
                "per_token_change_plus": magnitudes[("mean", -1, 0)]["per_token_norms"],
                "per_token_change_minus": magnitudes[("mean", control, 0)][
                    "per_token_norms"
                ],
                "rms_plus": magnitudes[("mean", -1, 0)]["rms"],
                "rms_minus": magnitudes[("mean", control, 0)]["rms"],
                "mean_distance_plus": float(
                    plan["distances"][-1][selectors["local"][0]].mean()
                ),
                "mean_distance_minus": float(
                    plan["distances"][control][selectors["local"][1]].mean()
                ),
                "mean_occupancy_plus": float(scan["occupancy"][cp].mean()),
                "mean_occupancy_minus": float(scan["occupancy"][cm].mean()),
                "measurements": measurements,
            }
        )
    return result, diagnostics


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    started = time.time()
    contract = verify_contract(args.contract)
    contract_sha = sha(args.contract)
    tasks = contract["tasks"]
    task = tasks[args.task_index]
    ds, shard = task["dataset"], task["shard_id"]
    output = args.output_root / ds / "parts" / f"part-{shard:04d}.parquet"
    if output.exists():
        meta = json.loads(
            pq.ParquetFile(output).schema_arrow.metadata[b"ctjepa_e6_refined"]
        )
        if meta["contract_sha256"] != contract_sha or bool(meta["pilot"]) != bool(
            args.limit_scans
        ):
            raise RuntimeError("existing output provenance mismatch")
        print(json.dumps({"status": "already_complete", "path": str(output)}))
        return
    wanted = {
        p["pair_id"]
        for p in contract["cohort"]
        if p["dataset"] == ds and p["shard_id"] == shard
    }
    matched_file = REGIONS / ds / "parts" / f"part-{shard:04d}.parquet"
    matched = {
        r["entity_id"]: r
        for r in pq.read_table(matched_file).to_pylist()
        if (r.get("pair_id") or r.get("pu_pair_id")) in wanted
    }
    manifest = json.loads((FOUNDATION / ds / "cache_manifest.json").read_text())
    scans = _rows(manifest, "scans", shard, local_dataset_root=FOUNDATION / ds)
    all_entities = _rows(
        manifest, "entities", shard, local_dataset_root=FOUNDATION / ds
    )
    by_scan = defaultdict(list)
    all_by_scan = defaultdict(list)
    for e in all_entities:
        all_by_scan[e["sample_id"]].append(e)
        if e["entity_id"] in matched:
            by_scan[e["sample_id"]].append(e)
    scans = [s for s in scans if by_scan[s["sample_id"]]]
    # Outcome-independent pilot ordering: prioritize scans with more finding families.
    scans.sort(
        key=lambda s: (
            -len(
                {
                    e.get("lesion_class", e.get("category"))
                    for e in by_scan[s["sample_id"]]
                }
            ),
            s["sample_id"],
        )
    )
    if args.limit_scans:
        scans = scans[: args.limit_scans]
    all_controls = pq.read_table(contract["controls_path"]).to_pylist()
    controls = defaultdict(list)
    for r in all_controls:
        if (
            r["dataset"] == ds
            and int(r["shard_id"]) == shard
            and r["entity_id"] in matched
        ):
            controls[r["entity_id"]].append(r)
    support = (
        _atlas_supports(
            scans, [e for s in scans for e in by_scan[s["sample_id"]]], STAGE3
        )
        if ds == "atlas"
        else {}
    )
    lookup = _stage4_lookup(STAGE4)
    device = torch.device("cuda")
    model, resolved = _load_model(Path(contract["checkpoint_path"]), device)
    directions = np.load(contract["student_directions_path"])
    output_rows = []
    rejections = Counter()
    numerics = []
    cache_files = []
    checked = set()
    for scan in scans:
        sample = scan["sample_id"]
        cache_name = str(stable_seed("ctjepa-e6-cache", ds + ":" + sample)) + ".pt"
        cache_path = args.cache_root / "contexts" / ds / cache_name
        if cache_path.exists():
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            if (
                cached["contract_sha256"] != contract_sha
                or cached["sample_id"] != sample
            ):
                raise RuntimeError("cached context mismatch")
        else:
            cached = prepare_scan(
                model,
                resolved,
                ds,
                scan,
                by_scan[sample],
                all_by_scan[sample],
                matched,
                controls,
                support,
                lookup,
                contract_sha,
                device,
            )
            save_cache(cache_path, cached)
        cache_files.append(
            {
                "path": str(cache_path),
                "sha256": sha(cache_path),
                "bytes": cache_path.stat().st_size,
                "sample_id": sample,
            }
        )
        counts = cached["counts"].numpy()
        supports = cached["supports"].numpy()
        coords = cached["grid"].numpy().astype(np.float64)
        annotation = counts[cached["annotation_index"]] > 0
        for mask in cached["masks"]:
            plans = []
            for pair, roles in cached["sources"].items():
                if pair not in wanted:
                    continue
                record = cached["records"][roles[-1]]
                support_index = int(record["support_index"])
                if support_index < 0:
                    raise RuntimeError("missing organ/lobe support")
                plan, reason = build_plan(
                    counts,
                    supports[support_index] > 0,
                    annotation,
                    roles,
                    mask["context"].numpy(),
                    mask["target"].numpy(),
                    coords,
                    stable_seed(
                        "ctjepa-e6-clean-pools",
                        f"{sample}:{pair}:{mask['mask_replay']}",
                    ),
                )
                if plan is None:
                    rejections[record["category"] + ":" + reason] += 1
                else:
                    plans.append((roles, plan, record))
            if not plans:
                continue
            base_loss = predict_l1(
                model,
                [mask["features"].to(device)],
                cached,
                mask,
                device,
                args.arm_batch,
            )[0]
            for roles, plan, record in plans:
                check = record["category"] not in checked
                rows, diag = evaluate_source(
                    model,
                    cached,
                    mask,
                    plan,
                    roles,
                    base_loss,
                    device,
                    directions,
                    args.arm_batch,
                    numerical=check,
                )
                output_rows.extend(rows)
                if check:
                    checked.add(record["category"])
                    numerics.append(
                        {
                            "dataset": ds,
                            "category": record["category"],
                            "sample_id": sample,
                            "pair_id": record["pair_id"],
                            "mask_replay": mask["mask_replay"],
                            **diag,
                        }
                    )
        print(
            json.dumps(
                {
                    "sample_completed": sample,
                    "events_so_far": len(output_rows),
                    "seconds": time.time() - started,
                }
            ),
            flush=True,
        )
    metadata = {
        "format": "ctjepa-e6-refined-part-v1",
        "contract_sha256": contract_sha,
        "dataset": ds,
        "shard_id": shard,
        "predictor_precision": "fp32_no_tf32",
        "checkpoint_sha256": contract["checkpoint_sha256"],
        "pilot": bool(args.limit_scans),
        "scans_run": len(scans),
        "rows": len(output_rows),
        "cache_files": cache_files,
        "rejections": dict(rejections),
        "numerics": numerics,
        "seconds": time.time() - started,
    }
    save_table(output, output_rows, metadata)
    write_json(output.with_suffix(".json"), metadata)
    print(
        json.dumps(
            {
                "status": "completed",
                "output": str(output),
                "rows": len(output_rows),
                "seconds": time.time() - started,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task-index", type=int, required=True)
    p.add_argument("--contract", type=Path, default=CONTRACT)
    p.add_argument("--output-root", type=Path, default=CACHE / "events")
    p.add_argument("--cache-root", type=Path, default=CACHE)
    p.add_argument("--limit-scans", type=int, default=0)
    p.add_argument("--arm-batch", type=int, default=4)
    run(p.parse_args())
