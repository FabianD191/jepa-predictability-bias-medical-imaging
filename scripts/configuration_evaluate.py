"""Evaluate hidden-target recovery across ViT-S configurations and context sizes."""

import argparse
import gc
import hashlib
import io
import json
import os
import sqlite3
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from ctjepa.evaluation.e3_replay import replay_preprocessing, stable_seed
from ctjepa.evaluation.masked_audit import cache_teacher, forward_with_masks
from ctjepa.masks.sampler import MaskSampler, MaskSamplerConfig
from scipy.spatial import cKDTree

from scripts import recovery_analysis as statistics
from scripts import recovery_protocol as common
from scripts.evaluation_checks import (
    CHECKPOINT,
    RESULTS,
    SETTINGS,
    STAGE4,
    receipt,
    root,
    sha,
    verify,
)
from scripts.evaluation_checks import load as read
from scripts.evaluation_checks import write_json as write_once
from scripts.exposure_replay import _read_stage4, _stage4_lookup
from scripts.recovery_extract_helpers import _nearest_context_mm
from scripts.recovery_fit_helpers import _baseline_design, _feature_design
from scripts.recovery_sensitivity_helpers import _rich_position_design
from scripts.recovery_statistics import summarize
from scripts.teacher_features import _load_model

CONTROL = root() / "configurations"
BULK = CONTROL / "cache"
REFERENCE = RESULTS / "recovery"
PLAN = CONTROL / "evaluation-plan.json"
ARMS = ("A0", "A1", "A2")


class Bundle:
    """Immutable parts, one writer per shard, DELETE journal for bounded inode use."""

    def __init__(self, path, signature, readonly=False):
        path = Path(path).resolve()
        assert path.is_relative_to(BULK)
        if readonly:
            self.db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(path)
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT)"
            )
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS parts (key TEXT PRIMARY KEY,digest TEXT,payload BLOB)"
            )
            self.db.execute(
                "INSERT OR IGNORE INTO metadata VALUES ('signature',?)", (signature,)
            )
            self.db.commit()
        assert self.db.execute(
            "SELECT value FROM metadata WHERE key='signature'"
        ).fetchone() == (signature,)

    def keys(self):
        return {r[0] for r in self.db.execute("SELECT key FROM parts")}

    def put(self, key, value):
        stream = io.BytesIO()
        torch.save(value, stream)
        payload = stream.getvalue()
        with self.db:
            self.db.execute(
                "INSERT INTO parts VALUES (?,?,?)",
                (key, hashlib.sha256(payload).hexdigest(), payload),
            )

    def get(self, key):
        digest, payload = self.db.execute(
            "SELECT digest,payload FROM parts WHERE key=?", (key,)
        ).fetchone()
        assert hashlib.sha256(payload).hexdigest() == digest
        return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)

    def close(self):
        self.db.close()


def enrich(mask, grid, scored, seed, fraction=0.32):
    """Expand around visible tokens; protect every original scored target.

    A small crop can have too many scored targets to attain .32. Cap additions
    instead of changing the scored population; report achieved fraction/caps.
    """
    xyz = grid.detach().cpu().numpy()
    n = len(xyz)
    context = mask.context_indices.cpu().numpy()
    targets = mask.target_indices.cpu().numpy()
    assert set(scored) <= set(targets) and not set(scored) & set(context)
    candidates = np.setdiff1d(targets, np.asarray(scored, dtype=int))
    desired = max(len(context), round(fraction * n))
    count = min(desired - len(context), len(candidates))
    if count:
        distances = cKDTree(xyz[context]).query(xyz[candidates], p=np.inf)[0]
        order = np.argsort(
            distances + np.random.default_rng(seed).uniform(0, 1e-4, len(candidates)),
            kind="stable",
        )
        added = candidates[order[:count]]
    else:
        added = np.empty(0, dtype=np.int64)
    new_context = np.sort(np.r_[context, added])
    new_target = np.setdiff1d(targets, added)
    assert set(scored) <= set(new_target) and not set(new_target) & set(new_context)
    assert set(context) <= set(new_context)
    result = replace(
        mask,
        context_indices=torch.as_tensor(
            new_context, device=mask.context_indices.device
        ),
        target_indices=torch.as_tensor(new_target, device=mask.target_indices.device),
    )
    return result, {
        "body_tokens": n,
        "original_context": len(context),
        "enriched_context": len(new_context),
        "desired_context": desired,
        "capped": len(new_context) < desired,
        "scored_targets": len(scored),
    }


def tensor_hash(x):
    return hashlib.sha256(x.cpu().numpy().astype("<i8").tobytes()).hexdigest()


def parity(actual, expected):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    rel = np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-12)
    cos = (a * b).sum(1) / np.maximum(
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12
    )
    assert rel.max() <= 0.02 and cos.min() >= 0.9995
    return {"max_relative_l2": float(rel.max()), "min_cosine": float(cos.min())}


def extract_part(model, part, lookup, mask_config, selected=None, reference=False):
    for role in ("tokens", "predictions", "scans"):
        assert sha(part[role]["path"]) == part[role]["sha256"]
    tr = pq.read_table(part["tokens"]["path"]).to_pylist()
    pr = pq.read_table(part["predictions"]["path"]).to_pylist()
    sr = pq.read_table(part["scans"]["path"]).to_pylist()
    tokens = defaultdict(list)
    preds = defaultdict(list)
    for i, r in enumerate(tr):
        tokens[r["sample_id"]].append((i, r))
    for i, r in enumerate(pr):
        preds[r["sample_id"]].append((i, r))
    arrays = {k: [] for k in ("teacher", "pred16", "pred32", "geometry32")}
    ti = []
    pi = []
    checks = []
    width = model.teacher_output_norm.normalized_shape[0]
    device = torch.device("cuda")
    for scan in sr:
        sid = scan["sample_id"]
        if (selected is not None and sid not in selected) or not tokens[sid]:
            continue
        started = time.monotonic()
        image, body, _ = _read_stage4(lookup[sid], STAGE4)
        empty = torch.empty((0, *image.shape), device=device, dtype=torch.bool)
        replay = replay_preprocessing(
            torch.as_tensor(image, device=device),
            torch.as_tensor(body, device=device),
            empty,
            empty,
            seed=stable_seed("ctjepa-e3c-crop-v1", part["dataset"] + ":" + sid),
            include_intensity=True,
        )
        del image, body, empty
        grid = replay.prepared.grid_coordinates_zyx[replay.prepared.keep]
        assert len(grid) == scan["retained_body_tokens"]
        assert json.loads(json.dumps(vars(replay.draw))) == json.loads(
            scan["draw_json"]
        )
        sampler = MaskSampler(
            MaskSamplerConfig(**mask_config),
            seed=stable_seed("ctjepa-e3c-mask-v1", part["dataset"] + ":" + sid),
        )
        masks = [sampler.sample_one(grid) for _ in range(8)]
        for m, old in zip(masks, json.loads(scan["masks_json"])):
            assert tensor_hash(m.context_indices) == old["context_sha256"]
            assert tensor_hash(m.target_indices) == old["target_sha256"]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            teacher = cache_teacher(model, [replay.prepared])
        tf = (
            teacher.features.float()
            .cpu()
            .numpy()[[r["token"] for _, r in tokens[sid]]]
            .astype("<f2")
        )
        assert np.isfinite(tf).all() and tf.shape[1] == width
        ti.extend(i for i, _ in tokens[sid])
        arrays["teacher"].append(tf)
        check = {"sample_id": sid, "enrichment": []}
        if reference:
            check["teacher_parity"] = parity(
                tf,
                np.stack(
                    [
                        np.frombuffer(r["teacher_feature_f16"], "<f2")
                        for _, r in tokens[sid]
                    ]
                ),
            )
        for mi, mask in enumerate(masks):
            rows = [(i, r) for i, r in preds[sid] if r["mask_replay"] == mi]
            if not rows:
                continue
            scored = [r["token"] for _, r in rows]
            richer, info = enrich(
                mask,
                grid,
                scored,
                stable_seed("c4-enrich32", part["dataset"] + ":" + sid + ":" + str(mi)),
            )
            check["enrichment"].append(info)
            pi.extend(i for i, _ in rows)
            for label, m in [("pred16", mask), ("pred32", richer)]:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    audit = forward_with_masks(
                        model, [replay.prepared], [m], teacher_cache=teacher
                    )
                positions = {
                    int(t): i for i, t in enumerate(m.target_indices.cpu().tolist())
                }
                values = (
                    audit.jepa.predictions.float()
                    .cpu()
                    .numpy()[[positions[t] for t in scored]]
                    .astype("<f2")
                )
                assert np.isfinite(values).all() and values.shape[1] == width
                arrays[label].append(values)
                if label == "pred16" and reference:
                    check.setdefault("prediction_parity", []).append(
                        parity(
                            values,
                            np.stack(
                                [
                                    np.frombuffer(r["predicted_feature_f16"], "<f2")
                                    for _, r in rows
                                ]
                            ),
                        )
                    )
                if label == "pred32":
                    nearest = (
                        _nearest_context_mm(
                            grid.float(),
                            torch.tensor(scored, device=device),
                            m.context_indices.to(device),
                        )
                        .cpu()
                        .numpy()
                    )
                    arrays["geometry32"].append(
                        np.c_[
                            np.full(len(rows), len(m.context_indices)),
                            np.full(len(rows), len(m.target_indices)),
                            nearest,
                        ].astype("<f4")
                    )
                del audit
        check["seconds"] = time.monotonic() - started
        checks.append(check)
        print(
            json.dumps(
                {
                    "part": part["shard"],
                    "dataset": part["dataset"],
                    "scan_seconds": check["seconds"],
                    "width": width,
                }
            ),
            flush=True,
        )
        del replay, teacher
        gc.collect()
        torch.cuda.empty_cache()
    result = {
        "source": part,
        "partial": selected is not None,
        "checks": checks,
        "width": width,
    }
    for name, values in arrays.items():
        ix = np.asarray(ti if name == "teacher" else pi)
        order = np.argsort(ix)
        matrix = (
            np.concatenate(values)
            if values
            else np.empty((0, 3 if name == "geometry32" else width), dtype="<f2")
        )
        result[name] = torch.from_numpy(matrix[order].copy())
        if selected is None:
            assert np.array_equal(
                ix[order], np.arange(len(tr) if name == "teacher" else len(pr))
            )
    return result


def load_scope(arm, dataset, bits):
    plan = read(PLAN)
    contract = plan
    rows = []
    source_ids = set()
    names = None
    bundles = {}
    checkpoint_hashes = set()
    for worker in range(4):
        done = read(CONTROL / "receipts" / f"eval-{arm}-{worker}.json")
        assert done["status"] == "passed"
        expected_digest = plan["models"][arm]["checkpoint"]["sha256"]
        assert done["checkpoint_sha256"] == expected_digest
        assert done["signature"] == plan_signature() + ":" + expected_digest
        checkpoint_hashes.add(done["checkpoint_sha256"])
        bundles[worker] = Bundle(
            BULK / "evaluation" / arm / f"features-{worker}.sqlite",
            done["signature"],
            readonly=True,
        )
    assert len(checkpoint_hashes) == 1
    for index, part in enumerate(contract["parts"]):
        if part["dataset"] != dataset:
            continue
        for role in ("tokens", "predictions", "scans", "receipt"):
            assert sha(part[role]["path"]) == part[role]["sha256"]
        data = bundles[index % 4].get(f"{dataset}/{part['shard']:04d}")
        assert not data["partial"]
        assert data["source"] == part and data["checkpoint_sha256"] == expected_digest
        names = names or read(part["receipt"]["path"])["organ_names"]
        for scan in pq.read_table(part["scans"]["path"]).to_pylist():
            if any(
                r["region_kind"] == "pathology"
                and common.in_scope_category(dataset, r["category"], bits)
                for r in json.loads(scan["entities_json"])
            ):
                source_ids.add(scan["sample_id"])
        selected = {}
        table = pq.read_table(part["tokens"]["path"], columns=common.TOKEN_COLUMNS)
        assert len(table) == len(data["teacher"])
        for i, r in enumerate(table.to_pylist()):
            included, positive = common.roles(r, bits)
            if r["sample_id"] in source_ids and (included or r["reference_extra"]):
                r.update(
                    pathology_label=positive if included else -1,
                    teacher_feature_f16=data["teacher"][i]
                    .numpy()
                    .astype("<f2")
                    .tobytes(),
                )
                selected[(r["sample_id"], r["token"])] = r
        table = pq.read_table(part["predictions"]["path"], columns=common.PRED_COLUMNS)
        assert len(table) == len(data["pred16"]) == len(data["pred32"])
        for i, p in enumerate(table.to_pylist()):
            r = selected.get((p["sample_id"], p["token"]))
            if r is None:
                continue
            geometry = data["geometry32"][i].numpy()
            rows.append(
                {
                    **r,
                    **p,
                    "pred16_feature": data["pred16"][i].numpy().astype("<f2").tobytes(),
                    "pred32_feature": data["pred32"][i].numpy().astype("<f2").tobytes(),
                    "visible32": int(geometry[0]),
                    "target32": int(geometry[1]),
                    "nearest32": float(geometry[2]),
                }
            )
        del data, selected, table
    for b in bundles.values():
        b.close()
    eligible = {r["sample_id"] for r in rows if r["pathology_label"] >= 0}
    rows = [r for r in rows if r["sample_id"] in eligible]
    rows.sort(key=lambda r: (r["sample_id"], r["token"], r["mask_replay"]))
    return rows, names


def fit(args):
    verify_execution()
    index = args.worker
    dataset, task = [
        ("atlas", "anatomy"),
        ("atlas", "pathology"),
        ("rex", "anatomy"),
        ("rex", "pathology"),
    ][index]
    name = f"{dataset}-pooled-{task}"
    original = read(REFERENCE / "analysis_contract.json")
    reference = read(REFERENCE / "analyses" / name / "report.json")
    done = CONTROL / "evaluation" / args.arm / name / "report.json"
    if done.exists():
        assert read(done)["execution_sha256"] == plan_signature()
        return
    rows, _ = load_scope(args.arm, dataset, 7 if dataset == "atlas" else 15)
    rows, labels = common.task_rows(rows, task, None)
    expected = original["scopes"][dataset + "-pooled"]["populations"][task]
    assert (
        common.key_hash(rows) == expected["keys_sha256"]
        and len(rows) == expected["rows"]
    )
    groups = np.asarray([r["group_id"] for r in rows])
    folds = np.asarray([r["outer_fold"] for r in rows])
    keys = [common.row_key(r) for r in rows]
    classes = np.unique(labels)
    outputs = {}
    logs = {}
    directory = BULK / "evaluation" / args.arm / name
    directory.mkdir(parents=True, exist_ok=True)

    def fitting(state, field=None, builder=None):
        cache = directory / (state + ".npy")
        meta = directory / (state + ".json")
        if meta.exists():
            m = read(meta)
            assert (
                m["keys_sha256"] == expected["keys_sha256"]
                and m["execution_sha256"] == plan_signature()
            )
            assert sha(cache) == m["probability_sha256"]
            return np.load(cache), m["fit_log"]
        features = (
            np.stack([np.frombuffer(r[field], "<f2") for r in rows]).astype(np.float32)
            if field
            else None
        )
        build = (lambda train: _feature_design(features, train)) if field else builder
        prob, cls, log = statistics.crossfit(build, labels, groups, folds, keys, task)
        assert np.array_equal(cls, classes)
        for fold, entry in log.items():
            assert (
                entry["fitted_row_sha256"]
                == reference["fit_log"]["teacher"][fold]["fitted_row_sha256"]
            )
        temp = cache.with_suffix(".npy.partial")
        with temp.open("wb") as f:
            np.save(f, prob)
        os.replace(temp, cache)
        write_once(
            meta,
            {
                "keys_sha256": expected["keys_sha256"],
                "execution_sha256": plan_signature(),
                "fit_log": log,
                "probability_sha256": sha(cache),
            },
        )
        return prob, log

    teacher, logs["teacher"] = fitting("teacher", "teacher_feature_f16")
    pred16, logs["pred16"] = fitting("pred16", "pred16_feature")
    outputs["context16"] = summarize(
        labels,
        {"teacher": teacher, "predicted": pred16},
        classes,
        groups,
        original["bootstrap_group_universes"][dataset],
        task,
        reference,
    )
    del pred16
    gc.collect()
    pred32, logs["pred32"] = fitting("pred32", "pred32_feature")
    for r in rows:
        r.update(
            visible_token_budget=r["visible32"],
            target_token_budget=r["target32"],
            nearest_visible_mm=r["nearest32"],
        )
    floor, logs["baseline32"] = fitting(
        "baseline32", builder=lambda train: _baseline_design(rows, train)
    )
    rich, logs["rich_baseline32"] = fitting(
        "rich_baseline32", builder=lambda train: _rich_position_design(rows, train)
    )
    outputs["context32_enriched"] = summarize(
        labels,
        {
            "teacher": teacher,
            "predicted": pred32,
            "baseline": floor,
            "rich_baseline": rich,
        },
        classes,
        groups,
        original["bootstrap_group_universes"][dataset],
        task,
        reference,
    )
    assert (
        outputs["context16"]["levels"]["teacher"]["skill"]
        == outputs["context32_enriched"]["levels"]["teacher"]["skill"]
    )
    result = {
        "status": "passed",
        "arm": args.arm,
        "dataset": dataset,
        "task": task,
        "population": reference["population"],
        "checkpoint_sha256": read(CONTROL / "receipts" / f"eval-{args.arm}-0.json")[
            "checkpoint_sha256"
        ],
        "training_configuration": read(PLAN)["models"][args.arm]["configuration"],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "keys_sha256": expected["keys_sha256"],
        "bootstrap": 1000,
        "seed": common.SEED,
        "execution_sha256": plan_signature(),
        "plan_sha256": sha(PLAN),
        "results": outputs,
        "fit_log": logs,
        "evaluation_note": "Context expands up to 32% with all scored targets hidden. Geometry probes are refitted for the enlarged context.",
    }
    write_once(done, common.finite(result))


def plan_signature():
    return sha(root() / "contract.json") + ":" + sha(PLAN)


def verify_execution():
    verify()
    plan = read(PLAN)
    for key in ("analysis_contract", "original_extraction_contract"):
        assert sha(plan[key]) == plan[key + "_sha256"]
    for item in plan["reference_reports"]:
        assert sha(item["path"]) == item["sha256"]
    return plan


def prepare():
    verify()
    source = Path(SETTINGS["recovery_extraction_contract"])
    source_contract = read(source)
    analysis = REFERENCE / "analysis_contract.json"
    feature_root = Path(SETTINGS["recovery_features"])
    parts = []
    scans = set()
    for dataset in ("atlas", "rex"):
        for shard in sorted(source_contract["datasets"][dataset]["shards"], key=int):
            name = f"part-{int(shard):04d}"
            part = {"dataset": dataset, "shard": int(shard)}
            part["receipt"] = receipt(
                feature_root / "receipts" / dataset / (name + ".json")
            )
            rr = read(part["receipt"]["path"])
            assert rr["contract_sha256"] == sha(source)
            outputs = {str(Path(v["path"]).resolve()): v for v in rr["outputs"]}
            for role in ("tokens", "predictions", "scans"):
                path = feature_root / role / dataset / "parts" / (name + ".parquet")
                item = receipt(path)
                assert item["sha256"] == outputs[str(path.resolve())]["sha256"]
                part[role] = item
            scans.update(
                r["sample_id"]
                for r in pq.read_table(
                    part["scans"]["path"], columns=["sample_id"]
                ).to_pylist()
            )
            parts.append(part)
    metadata = Path(SETTINGS["sampling_metadata"])
    records = pq.read_table(
        metadata, columns=["sample_id", "split_group_id", "corrected_pretrain"]
    ).to_pylist()
    by_id = {r["sample_id"]: r for r in records}
    training = {r["sample_id"] for r in records if r["corrected_pretrain"]}
    train_groups = {r["split_group_id"] for r in records if r["corrected_pretrain"]}
    assert scans <= set(by_id) and not scans & training
    assert not {by_id[s]["split_group_id"] for s in scans} & train_groups
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    mask_config = state["resolved_config"]["mask"]
    del state
    assert mask_config["context_ratio"] == 0.2 and mask_config["context_dropout"] == 0.2
    models = {}
    initial_hashes = set()
    for arm in ARMS:
        path = Path(SETTINGS["configuration_checkpoints"][arm])
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        cfg = state["resolved_config"]
        assert (
            state["position"]["epoch"] == 12
            and state["position"]["schedule_offset"] == 0
        )
        assert state["schedules"]["presentations"] == 12 * 95806
        del state
        expected_context = 0.4 if arm == "A1" else 0.2
        expected_loss = "half_mse" if arm == "A2" else "l1"
        assert (
            cfg["model"]["variant"] == "vit_s"
            and cfg["mask"]["context_ratio"] == expected_context
        )
        assert cfg["optim"]["c4_loss"] == expected_loss
        assert (
            cfg["optim"]["main_epochs"],
            cfg["optim"]["cooldown_epochs"],
            cfg["optim"]["ema_start"],
        ) == (10, 2, 0.996)
        initial = receipt(path.parent / "initial-state.json")
        initial_hashes.add(read(initial["path"])["sha256"])
        models[arm] = {
            "checkpoint": receipt(path),
            "initial_state": initial,
            "configuration": {
                "variant": "vit_s",
                "context_ratio": expected_context,
                "loss": expected_loss,
                "main_epochs": 10,
                "cooldown_epochs": 2,
                "ema_start": 0.996,
            },
        }
    assert len(initial_hashes) == 1, (
        "The three models must start from identical weights"
    )
    reports = [
        receipt(REFERENCE / "analyses" / f"{ds}-pooled-{task}" / "report.json")
        for ds in ("atlas", "rex")
        for task in ("anatomy", "pathology")
    ]
    write_once(
        PLAN,
        {
            "parts": parts,
            "models": models,
            "original_mask_config": mask_config,
            "analysis_contract": str(analysis),
            "analysis_contract_sha256": sha(analysis),
            "original_extraction_contract": str(source),
            "original_extraction_contract_sha256": sha(source),
            "reference_reports": reports,
            "training_metadata": receipt(metadata),
            "split_audit": {
                "evaluation_scans": len(scans),
                "training_records": len(training),
                "sample_overlap": 0,
                "group_overlap": 0,
            },
            "bootstrap": 1000,
            "seed": common.SEED,
            "training_seed_replications": 1,
            "enrichment": "Nearest original visible token in Chebyshev grid distance; fixed jitter seed; protect scored targets; cap if needed.",
            "primary_contrasts": "A1-A0 and A2-A0 pathology-minus-anatomy shortfall gap at original context on both datasets; Holm4.",
        },
    )


def run_extract(args):
    plan = verify_execution()
    worker = args.worker
    source = plan["models"][args.arm]["checkpoint"]
    checkpoint = Path(source["path"])
    assert sha(checkpoint) == source["sha256"]
    signature = plan_signature() + ":" + source["sha256"]
    done = CONTROL / "receipts" / f"eval-{args.arm}-{worker}.json"
    if done.exists():
        assert read(done)["signature"] == signature
        return
    bundle = Bundle(
        BULK / "evaluation" / args.arm / f"features-{worker}.sqlite", signature
    )
    model, _ = _load_model(checkpoint, torch.device("cuda"))
    assert model.teacher_output_norm.normalized_shape[0] == 384
    parts = [p for i, p in enumerate(plan["parts"]) if i % 4 == worker]
    lookup = _stage4_lookup(STAGE4)
    enrichments = []
    for part in parts:
        key = f"{part['dataset']}/{part['shard']:04d}"
        if key in bundle.keys():
            data = bundle.get(key)
        else:
            data = extract_part(model, part, lookup, plan["original_mask_config"])
            data["checkpoint_sha256"] = source["sha256"]
            bundle.put(key, data)
        enrichments.extend(e for c in data["checks"] for e in c["enrichment"])
        del data
    assert bundle.keys() == {f"{p['dataset']}/{p['shard']:04d}" for p in parts}
    bundle.close()
    fractions = [e["enriched_context"] / e["body_tokens"] for e in enrichments]
    write_once(
        done,
        {
            "status": "passed",
            "signature": signature,
            "checkpoint_sha256": source["sha256"],
            "parts": len(parts),
            "enrichment": {
                "events": len(enrichments),
                "capped_events": sum(e["capped"] for e in enrichments),
                "fraction_sum": sum(fractions),
                "fraction_min": min(fractions),
                "fraction_max": max(fractions),
            },
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "extract", "fit"])
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--worker", type=int, choices=range(4), default=0)
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.arm is None:
        p.error("--arm is required for extract/fit")
    elif args.action == "extract":
        run_extract(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
