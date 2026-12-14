"""Compare input and final-layer deletion of pathology-overlapping tokens."""

import argparse
import time
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import torch
from ctjepa.evaluation.extraction import (
    FrozenEncoderConfig,
    FrozenProjectEncoder,
    _prepare,
    stage4_rows,
)
from ctjepa.evaluation.pack import EmbeddingPack
from ctjepa.evaluation.probes import ClassifyThenAggregateMIL
from ctjepa.models.vit3d import cu_seqlens_from_lengths

from scripts.evaluation_checks import (
    CHECKPOINT,
    EXPECTED_C1,
    FAMILIES,
    PACKS,
    RESULTS,
    STAGE4,
    c1_statistics,
    checkpoint_sha,
    json,
    load,
    output,
    provenance,
    root,
    sha,
    signature,
    verify,
    write_json,
    write_table,
)
from scripts.evaluation_storage import Store


def head_maps(head, features):
    with torch.no_grad():
        (logits, attention, instance) = head(
            features[None],
            torch.ones((1, len(features)), device=features.device, dtype=torch.bool),
        )
    weight = attention[0].float().cpu().numpy()
    value = instance[0].float().cpu().numpy()
    contribution = weight * value
    np.testing.assert_allclose(
        logits[0].cpu().numpy(),
        contribution.astype(np.float64).sum(0),
        atol=2e-05,
        rtol=1e-06,
    )
    return (logits[0].float().cpu().numpy(), weight, contribution)


def analytic_deletion(weight, contribution, ids, col):
    keep = np.ones(len(weight), bool)
    keep[ids] = False
    w = weight[:, col].astype(np.float64)
    v = contribution[:, col].astype(np.float64)
    return float(v.sum() - v[keep].sum() / w[keep].sum())


@torch.inference_mode()
def encode_subset(encoder, patches, coordinates, ids):
    ids = torch.as_tensor(ids, device=patches.device, dtype=torch.long)
    if not len(ids):
        raise ValueError("Cannot remove every patch token")
    if len(torch.unique(ids)) != len(ids):
        raise ValueError("Duplicate retained token")
    with torch.autocast(
        patches.device.type, dtype=torch.bfloat16, enabled=patches.is_cuda
    ):
        features = encoder.encoder(
            patches[ids],
            coordinates[ids],
            cu_seqlens_from_lengths([len(ids)], patches.device),
            len(ids),
        )
    return features.to(torch.float16).to(torch.float32)


def load_models():
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    c = state["resolved_config"]
    cfg = FrozenEncoderConfig(
        variant=c["model"]["variant"],
        state_key="student",
        patch_size_zyx=tuple(c["data"]["patch_size_zyx"]),
        spacing_xyz=tuple(c["data"]["spacing_xyz"]),
        maximum_extent_mm=c["data"]["maximum_extent_mm"],
    )
    del state
    encoder = FrozenProjectEncoder(CHECKPOINT, cfg, STAGE4, device="cuda")
    assert encoder.provenance.checkpoint_sha256 == checkpoint_sha()
    encoder.encoder.requires_grad_(False)
    encoder.projection.requires_grad_(False)
    heads = {}
    for ds in ["atlas", "rex"]:
        state = torch.load(
            RESULTS / "mil-localization" / ds / "head.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert state["checkpoint_sha256"] == checkpoint_sha()
        head = ClassifyThenAggregateMIL(state["width"], len(state["label_names"])).to(
            "cuda"
        )
        head.load_state_dict(state["state_dict"])
        head.eval().requires_grad_(False)
        heads[ds] = head
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return (encoder, heads)


def run(worker, pilot=False):
    contract = verify()
    for item in load(root() / "input-deletion/prepared.json")["inputs"]:
        assert sha(item["path"]) == item["sha256"], item["path"]
    tol = contract["input-deletion"]
    started = time.monotonic()
    if not pilot:
        assert load(root() / "input-deletion/pilot-passed.json")["status"] == "passed"
    path = task_path(worker, pilot)
    rows = pq.read_table(path).to_pylist()
    prefix = "pilot" if pilot else "worker-" + f"{worker:03d}"
    done = root() / "input-deletion" / f"{prefix}-complete.json"
    if done.exists():
        assert load(done)["signature"] == signature(path)
        return
    store = Store(root() / "input-deletion" / f"{prefix}.sqlite", signature(path))
    keys = store.keys()
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["dataset"], r["sample_id"]].append(r)
    checks = []
    if rows:
        (encoder, heads) = load_models()
        packs = {ds: EmbeddingPack(PACKS[ds]) for ds in ["atlas", "rex"]}
        images = {
            r["sample_id"]: r
            for r in stage4_rows(
                STAGE4 / "index.parquet", {r["sample_id"] for r in rows}
            )
        }
    for i, ((ds, sid), tasks) in enumerate(sorted(grouped.items())):
        todo = [r for r in tasks if ds + ":" + sid + ":" + r["category"] not in keys]
        if not todo:
            continue
        pack = packs[ds]
        head = heads[ds]
        scan = _prepare(images[sid], STAGE4, encoder.config, torch.device("cuda"))
        np.testing.assert_allclose(
            scan.coords_mm, pack.coords_mm(sid), rtol=0, atol=1e-05
        )
        np.testing.assert_array_equal(
            scan.occupancy[scan.keep].cpu().numpy(), pack.occupancy(sid)
        )
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            embedded = (
                encoder.projection(scan.channels[None])[0]
                .flatten(1)
                .transpose(0, 1)[scan.keep]
            )
            coords = scan.rope_coordinates_zyx[scan.keep].to(embedded.dtype)
        assert len(embedded) == pack.length(sid) == tasks[0]["token_count"]
        keep = np.arange(len(embedded))
        zero = encode_subset(encoder, embedded, coords, keep)
        cached = torch.from_numpy(
            np.array(pack.tokens(sid), dtype=np.float32, copy=True)
        ).to("cuda")
        diff = zero - cached
        feature_max = float(diff.abs().max())
        feature_rmse = float(diff.square().mean().sqrt())
        assert (
            feature_max <= tol["parity_feature_max_abs"]
            and feature_rmse <= tol["parity_feature_rmse"]
        ), (sid, "features", feature_max, feature_rmse)
        (logits, w, contribution) = head_maps(head, zero)
        (cached_logits, cw, cc) = head_maps(head, cached)
        np.testing.assert_array_equal(logits, cached_logits)
        target = np.asarray(tasks[0]["cached_logits"])
        logit_error = float(np.max(np.abs(logits - target)))
        cached_head_error = float(np.max(np.abs(cached_logits - target)))
        assert (
            logit_error <= tol["parity_logit_max_abs"]
            and cached_head_error <= tol["parity_logit_max_abs"]
        ), (sid, "logits", logit_error, cached_head_error)
        if pilot:
            original = next(encoder.produce([images[sid]], batch_size=1))
            native = torch.from_numpy(
                original.tokens.astype(np.float16).astype(np.float32)
            ).to("cuda")
            torch.testing.assert_close(native, zero, atol=0, rtol=0)
        for task in todo:
            ids = task["drop_ids"]
            col = task["class_index"]
            assert len(ids) == task["removed_tokens"]
            final = analytic_deletion(cw, cc, ids, col)
            final_error = abs(final - task["final_delta"])
            assert final_error <= tol["parity_deletion_max_abs"], (
                sid,
                task["category"],
                "final_deletion",
                final_error,
            )
            kept = np.setdiff1d(keep, ids, assume_unique=True)
            assert (
                len(kept) + len(ids) == len(keep)
                and len(np.intersect1d(kept, ids)) == 0
            )
            features = encode_subset(encoder, embedded, coords, kept)
            (intervention, _, _) = head_maps(head, features)
            row = {
                k: task[k]
                for k in [
                    "dataset",
                    "sample_id",
                    "category",
                    "group_id",
                    "token_count",
                    "removed_tokens",
                    "cached_logit",
                    "final_delta",
                    "margin",
                ]
            }
            row.update(
                input_delta=float(task["cached_logit"] - intervention[col]),
                intervened_logit=float(intervention[col]),
                zero_drop_logit=float(logits[col]),
                zero_drop_residual=float(logits[col] - task["cached_logit"]),
                feature_max_abs=feature_max,
                feature_rmse=feature_rmse,
                logit_max_abs=logit_error,
                cached_head_logit_max_abs=cached_head_error,
                final_deletion_error=final_error,
                input_delta_zero_corrected=float(logits[col] - intervention[col]),
                remaining_tokens=len(kept),
            )
            assert np.isfinite(row["input_delta"])
            key = ds + ":" + sid + ":" + task["category"]
            store.put(key, {}, row)
            checks.append(row)
        print(
            json.dumps(
                {
                    "item": "input-deletion",
                    "worker": worker,
                    "pilot": pilot,
                    "scans_done": i + 1,
                    "scans_total": len(grouped),
                    "elapsed": time.monotonic() - started,
                    "feature_max_abs": feature_max,
                    "logit_error": logit_error,
                }
            ),
            flush=True,
        )
        del scan, embedded, zero, cached, features
    expected = {r["dataset"] + ":" + r["sample_id"] + ":" + r["category"] for r in rows}
    assert store.keys() == expected
    all_rows = [store.get(k)[1] for k in sorted(expected)]
    store.close()
    report = {
        "status": "passed",
        "signature": signature(path),
        "provenance": provenance(),
        "scan_families": len(rows),
        "scans": len(grouped),
        "elapsed_seconds": time.monotonic() - started,
        "max_feature_abs": max((r["feature_max_abs"] for r in all_rows), default=0.0),
        "max_feature_rmse": max((r["feature_rmse"] for r in all_rows), default=0.0),
        "max_logit_abs": max((r["logit_max_abs"] for r in all_rows), default=0.0),
        "max_final_deletion_error": max(
            (r["final_deletion_error"] for r in all_rows), default=0.0
        ),
    }
    write_json(done, report)
    if pilot:
        write_json(root() / "input-deletion/pilot-passed.json", report)


def collect():
    rows = []
    for worker in range(32):
        prefix = "worker-" + f"{worker:03d}"
        path = task_path(worker)
        tasks = pq.read_table(path).to_pylist()
        done = load(root() / "input-deletion" / f"{prefix}-complete.json")
        assert done["status"] == "passed"
        assert done["signature"] == signature(path)
        db = Store(
            root() / "input-deletion" / f"{prefix}.sqlite", done["signature"], True
        )
        expected = {
            r["dataset"] + ":" + r["sample_id"] + ":" + r["category"] for r in tasks
        }
        assert db.keys() == expected
        rows.extend((db.get(k)[1] for k in sorted(expected)))
        db.close()
    return rows


def analyze():
    verify()
    rows = collect()
    results = {}
    old = load(RESULTS / "token-deletion/necessity.json")["families"]
    for ds in FAMILIES:
        for cat in FAMILIES[ds]:
            rr = [r for r in rows if (r["dataset"], r["category"]) == (ds, cat)]
            name = ds + ":" + cat
            if not rr:
                raise RuntimeError("Missing family " + name)
            assert len(rr) == EXPECTED_C1[name]
            s = c1_statistics(rr, rr[0]["margin"])
            ref = old[ds + "/" + cat]
            assert abs(s["final_percent"] - ref["necessity_percent"]) < 1e-10
            np.testing.assert_allclose(
                s["final_ci95"], ref["necessity_percent_95ci"], atol=1e-10, rtol=0
            )
            s["max_zero_drop_logit_residual"] = max(
                (abs(r["zero_drop_residual"]) for r in rr)
            )
            s["median_zero_drop_logit_residual"] = float(
                np.median([r["zero_drop_residual"] for r in rr])
            )
            results[name] = s
    prefix = "results"
    write_json(
        root() / "input-deletion" / f"{prefix}.json",
        {
            "status": "passed",
            "provenance": provenance(),
            "families": results,
            "interpretation": "Conditional on the original head and fixed original full-sample margin. ReX annotations are partial; token removal need not remove all disease.",
            "multiplicity": "Pointwise descriptive percentile intervals; no family-wise testing claim.",
        },
    )
    write_table(
        root() / "input-deletion" / f"{prefix}_rows.parquet", rows, provenance()
    )
    import csv

    with output(root() / "input-deletion" / f"{prefix}_table.csv").open(
        "x", newline=""
    ) as f:
        fields = [
            "family",
            "n",
            "groups",
            "margin_logit",
            "final_percent",
            "final_ci95",
            "input_percent",
            "input_ci95",
            "input_minus_final_pp",
            "input_minus_final_ci95",
            "tokens_removed_median",
            "tokens_removed_iqr",
            "fraction_removed_median",
            "max_zero_drop_logit_residual",
            "bootstrap",
        ]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for name, s in results.items():
            w.writerow({"family": name, **s})


def task_path(worker, pilot=False):
    return (
        root()
        / "input-deletion"
        / ("pilot-tasks.parquet" if pilot else f"prepared/part-{worker:03d}.parquet")
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["pilot", "run", "analyze"])
    p.add_argument("--worker", type=int, choices=range(32), default=0)
    a = p.parse_args()
    if a.action == "analyze":
        analyze()
    else:
        run(a.worker, a.action == "pilot")


if __name__ == "__main__":
    main()
