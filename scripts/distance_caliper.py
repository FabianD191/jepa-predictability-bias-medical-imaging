"""Score shared targets for token-disjoint regions with a 24 mm distance caliper."""

import argparse
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch

from scripts.evaluation_checks import (
    C2FAMILIES,
    CHECKPOINT,
    EXPECTED_C2,
    RESULTS,
    Path,
    checkpoint_sha,
    correct,
    json,
    load,
    output,
    provenance,
    receipt,
    retained,
    root,
    sha,
    signature,
    summarize_effect,
    verify,
    write_json,
    write_table,
)
from scripts.evaluation_storage import Store
from scripts.intervention_replay import altered, predict_l1


def original_values(row, variant="mean", scope="shared"):
    ms = [
        m
        for m in row["measurements"]
        if m["variant"] == variant and m["target_scope"] == scope
    ]
    if not ms:
        return None
    values = {
        k: float(np.mean([m[k] for m in ms]))
        for k in ["base_plus", "base_minus", "region_plus", "region_minus"]
    }
    values["raw"] = (values["region_plus"] - values["base_plus"]) - (
        values["region_minus"] - values["base_minus"]
    )
    values["baseline"] = (values["base_plus"] + values["base_minus"]) / 2
    values["cost_minus"] = values["region_minus"] - values["base_minus"]
    values["delta"] = (
        float(
            np.mean(
                [
                    m["region_plus"]
                    - m["reference_plus"]
                    - m["region_minus"]
                    + m["reference_minus"]
                    for m in ms
                ]
            )
        )
        if all(m["reference_plus"] is not None for m in ms)
        else values["raw"]
    )
    return values


def geometry(row, cache):
    ids = np.array(row["targets_shared"], int)
    xyz = cache["grid"].numpy().astype(np.float64) * 24
    cp = xyz[row["region_tokens_plus"]].mean(0)
    cm = xyz[row["region_tokens_minus"]].mean(0)
    dp = np.linalg.norm(xyz[ids] - cp, axis=1)
    dm = np.linalg.norm(xyz[ids] - cm, axis=1)
    assert np.all((dp >= 24 - 1e-8) & (dp <= 96 + 1e-8)) and np.all(
        (dm >= 24 - 1e-8) & (dm <= 96 + 1e-8)
    )
    weights = (0.1 + 0.9 * cache["occupancy"].numpy()[ids]).astype(np.float64)
    delta = dp - dm
    assert np.max(np.abs(delta)) <= np.linalg.norm(cp - cm) + 1e-8
    return {
        "shared_tokens": ids.tolist(),
        "weights": weights.tolist(),
        "d_plus": dp.tolist(),
        "d_minus": dm.tolist(),
        "signed_distance": float(np.average(delta, weights=weights)),
        "absolute_distance": float(np.average(np.abs(delta), weights=weights)),
        "centroid_separation": float(np.linalg.norm(cp - cm)),
    }


def setup_predictor():
    from ctjepa.models.predictor import JEPAPredictor

    assert sha(CHECKPOINT) == checkpoint_sha()
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    cfg = state["resolved_config"]["model"]
    net = JEPAPredictor(
        768,
        width=cfg["predictor_width"],
        depth=cfg["predictor_depth"],
        heads=cfg["predictor_heads"],
        activation_checkpointing=False,
    )
    net.load_state_dict(state["predictor"])
    net.to("cuda").eval().requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return SimpleNamespace(predictor=net)


def weighted(values, weights, selection=None):
    selected = np.arange(len(weights)) if selection is None else np.asarray(selection)
    w = np.asarray(weights, dtype=np.float64)[selected]
    return float(np.dot(np.asarray(values, dtype=np.float64)[selected], w) / w.sum())


def evaluate(model, cache, mask, event, baseline, batch=4, pilot=False):

    base = mask["features"].to("cuda").float()
    local = np.full(len(cache["grid"]), -1, int)
    local[mask["context"].numpy()] = np.arange(len(mask["context"]))
    rp = local[event["region_tokens_plus"]]
    rm = local[event["region_tokens_minus"]]
    assert min(rp.min(), rm.min()) >= 0
    replacement = torch.from_numpy(
        np.frombuffer(event["mean_replacement_f32"], "<f4").copy()
    ).to("cuda")
    donor = local[event["donor_tokens"]]
    assert np.all(donor >= 0)
    assert torch.max(torch.abs(replacement - base[donor].mean(0))).item() < 1e-6
    arms = []
    indices = {}
    dedup = {}
    magnitudes = {}

    def add(label, positions, alpha=1.0):
        positions = np.asarray(positions, int)
        key = (tuple(positions.tolist()), float(alpha))
        if key not in dedup:
            arm, mag = altered(base, positions, replacement, alpha)
            dedup[key] = len(arms)
            arms.append(arm)
            magnitudes[key] = mag
        indices[label] = dedup[key]
        return magnitudes[key]

    add("plus", rp)
    add("minus", rm)
    for role in ["plus", "minus"]:
        for j, ids in enumerate(event["reference_tokens_" + role]):
            pos = local[ids]
            assert np.all(pos >= 0)
            add(f"ref_{role}_{j}", pos)
    values = predict_l1(
        model, arms, cache, mask, torch.device("cuda"), batch_size=batch
    )
    position = np.full(len(cache["grid"]), -1, int)
    position[mask["target"].numpy()] = np.arange(len(mask["target"]))
    select = position[event["shared_tokens"]]
    assert np.all(select >= 0)
    arrays = {"base": baseline[select].astype(np.float32)}
    for label, i in indices.items():
        if not label.startswith("ref_"):
            arrays[label] = values[i][select].astype(np.float32)
    for role in ["plus", "minus"]:
        arrays["ref_" + role] = np.mean(
            np.stack(
                [values[indices[f"ref_{role}_{j}"]][select] for j in range(8)]
            ).astype(np.float64),
            axis=0,
        )
    checks = {"arms": len(arms)}
    w = event["weights"]
    mean = {k: weighted(v, w) for k, v in arrays.items()}
    anchor = event["anchors"]["mean"]
    errors = [
        abs(mean[k] - anchor[field])
        for k, field in [
            ("base", "base_plus"),
            ("plus", "region_plus"),
            ("minus", "region_minus"),
        ]
    ]
    delta = mean["plus"] - mean["ref_plus"] - mean["minus"] + mean["ref_minus"]
    errors.append(abs(delta - anchor["delta"]))
    if pilot:
        reverse = predict_l1(
            model,
            [arms[indices["minus"]], arms[indices["plus"]], base],
            cache,
            mask,
            torch.device("cuda"),
            batch_size=1,
        )
        checks["batch_order_max_error"] = max(
            float(np.max(np.abs(reverse[0] - values[indices["minus"]]))),
            float(np.max(np.abs(reverse[1] - values[indices["plus"]]))),
            float(np.max(np.abs(reverse[2] - baseline))),
        )
        assert checks["batch_order_max_error"] <= 1e-5
    checks["anchor_max_abs_error"] = max(errors)
    assert max(errors) <= 1e-5, (event["event_id"], checks)
    assert all(np.isfinite(v).all() for v in arrays.values())
    return arrays, checks


def event_readout(event, arrays, selection):
    w = event["weights"]
    v = {
        k: weighted(arrays[k], w, selection)
        for k in ["base", "plus", "minus", "ref_plus", "ref_minus"]
    }
    dd = np.asarray(event["d_plus"]) - event["d_minus"]
    weights = np.asarray(w)[selection]
    return {
        "pair_id": event["pair_id"],
        "group_id": event["group_id"],
        "event_id": event["event_id"],
        "delta": v["plus"] - v["ref_plus"] - v["minus"] + v["ref_minus"],
        "raw": v["plus"] - v["minus"],
        "baseline": v["base"],
        "cost_minus": v["minus"] - v["base"],
        "signed_distance": float(np.average(dd[selection], weights=weights)),
        "absolute_distance": float(np.average(np.abs(dd[selection]), weights=weights)),
    }


def select_targets(event):
    # Check actual token identities, not only a saved overlap count.
    overlap = len(set(event["region_tokens_plus"]) & set(event["region_tokens_minus"]))
    assert overlap == event["region_token_overlap"]
    if overlap:
        return np.empty(0, dtype=int)
    selected = np.flatnonzero(
        np.abs(np.asarray(event["d_plus"]) - event["d_minus"]) <= 24.0 + 1e-9
    )
    return selected if len(selected) >= 8 else np.empty(0, dtype=int)


def prepare():
    verify()
    events = []
    validation = load(RESULTS / "interventions/validation.json")
    for entry in validation["parts"]:
        path = Path(entry["path"])
        if entry.get("sha256"):
            assert sha(path) == entry["sha256"]
        q = pq.ParquetFile(path)
        if not q.metadata.num_rows:
            continue
        meta = json.loads(q.schema_arrow.metadata[b"ctjepa_e6_refined"])
        caches = {r["sample_id"]: r for r in meta["cache_files"]}
        grouped = defaultdict(list)
        for row in q.read().to_pylist():
            if row["control_index"] == 0 and len(row["targets_shared"]) >= 8:
                grouped[row["sample_id"]].append(row)
        for sid, rows in grouped.items():
            source = caches[sid]
            assert sha(source["path"]) == source["sha256"]
            cache = torch.load(
                source["path"], map_location="cpu", weights_only=False, mmap=True
            )
            assert cache["sample_id"] == sid
            for row in rows:
                values = original_values(row)
                if values is None:
                    continue
                e = {
                    k: row[k]
                    for k in [
                        "dataset",
                        "sample_id",
                        "pair_id",
                        "group_id",
                        "category",
                        "event_id",
                        "mask_replay",
                        "region_tokens_plus",
                        "region_tokens_minus",
                        "region_token_overlap",
                        "donor_tokens",
                        "reference_tokens_plus",
                        "reference_tokens_minus",
                        "mean_replacement_f32",
                    ]
                }
                e.update(geometry(row, cache))
                e.update(values)
                e.update(
                    anchors={"mean": values},
                    cache_path=source["path"],
                    cache_sha256=source["sha256"],
                )
                events.append(e)
    saved = load(RESULTS / "interventions/reporting_options.json")["results"]
    for ds, cat in C2FAMILIES:
        name = ds + ":" + cat
        subset = [e for e in events if (e["dataset"], e["category"]) == (ds, cat)]
        stats = summarize_effect(subset, name + ":0:mean:shared")
        assert (stats["pairs"], stats["groups"], stats["events"]) == EXPECTED_C2[name]
        ref = saved[name + ":shared"]
        np.testing.assert_allclose(
            stats["metrics"]["delta"]["mean"], ref["delta"]["mean"], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            stats["metrics"]["delta"]["ci95"], ref["delta"]["ci95"], atol=1e-12, rtol=0
        )
    # Keep originally eligible pairs before filtering; reapply event support below.
    retained_events = []
    for ds, cat in C2FAMILIES:
        subset = [e for e in events if (e["dataset"], e["category"]) == (ds, cat)]
        retained_events.extend(
            e
            for rows in retained(subset).values()
            for e in rows
            if len(select_targets(e)) >= 8
        )
    scans = sorted({(e["dataset"], e["sample_id"]) for e in retained_events})
    assign = {s: i % 32 for i, s in enumerate(scans)}
    for worker in range(32):
        write_table(
            root() / "distance-caliper/prepared" / f"part-{worker:03d}.parquet",
            [
                e
                for e in retained_events
                if assign[(e["dataset"], e["sample_id"])] == worker
            ],
            provenance(),
        )
    write_json(
        root() / "distance-caliper/prepared.json",
        {
            "events": len(retained_events),
            "source_validation": receipt(RESULTS / "interventions/validation.json"),
            "caliper_mm": 24,
            "minimum_targets": 8,
            "minimum_events": 8,
            "minimum_inferential_pairs": 100,
            "provenance": provenance(),
        },
    )


def run(worker):
    verify()
    path = root() / "distance-caliper/prepared" / f"part-{worker:03d}.parquet"
    rows = pq.read_table(path).to_pylist()
    sig = signature(path)
    done = root() / "distance-caliper" / f"worker-{worker:03d}-complete.json"
    if done.exists():
        assert load(done)["signature"] == sig
        return
    db = Store(root() / "distance-caliper" / f"worker-{worker:03d}.sqlite", sig)
    expected = {e["event_id"] for e in rows}
    assert db.keys() <= expected
    model = setup_predictor() if rows else None
    scan_key = None
    mask_key = None
    for e in sorted(
        rows, key=lambda x: (x["cache_path"], x["mask_replay"], x["event_id"])
    ):
        if e["event_id"] in db.keys():
            continue
        if scan_key != e["cache_path"]:
            assert sha(e["cache_path"]) == e["cache_sha256"]
            cache = torch.load(
                e["cache_path"], map_location="cpu", weights_only=False, mmap=True
            )
            scan_key = e["cache_path"]
            mask_key = None
            masks = {m["mask_replay"]: m for m in cache["masks"]}
        mask = masks[e["mask_replay"]]
        if mask_key != e["mask_replay"]:
            baseline = predict_l1(
                model,
                [mask["features"].to("cuda").float()],
                cache,
                mask,
                torch.device("cuda"),
                batch_size=1,
            )[0]
            mask_key = e["mask_replay"]
        # Every call predicts the original full target sequence; selection is only a readout.
        arrays, check = evaluate(model, cache, mask, e, baseline, pilot=True)
        db.put(e["event_id"], arrays, check)
    assert db.keys() == expected
    db.close()
    write_json(
        done,
        {
            "status": "passed",
            "signature": sig,
            "events": len(rows),
            "provenance": provenance(),
        },
    )


def analyze():
    verify()
    views = defaultdict(list)
    for worker in range(32):
        path = root() / "distance-caliper/prepared" / f"part-{worker:03d}.parquet"
        done = load(root() / "distance-caliper" / f"worker-{worker:03d}-complete.json")
        assert done["status"] == "passed" and done["signature"] == signature(path)
        db = Store(
            root() / "distance-caliper" / f"worker-{worker:03d}.sqlite",
            done["signature"],
            readonly=True,
        )
        for e in pq.read_table(path).to_pylist():
            arrays, _ = db.get(e["event_id"])
            selected = select_targets(e)
            assert len(selected) >= 8
            views[e["dataset"] + ":" + e["category"]].append(
                event_readout(e, arrays, selected)
            )
        db.close()
    results = {
        ds + ":" + cat: summarize_effect(
            views[ds + ":" + cat], ds + ":" + cat + ":0:mean:shared"
        )
        for ds, cat in C2FAMILIES
    }
    for ds, method in [("atlas", "holm"), ("rex", "bh")]:
        pp = {
            name: r["metrics"]["delta"]["bootstrap_sign_p"]
            if r["support_gate_passed"]
            else 1.0
            for name, r in results.items()
            if name.startswith(ds + ":")
        }
        for name, p in correct(pp, method).items():
            results[name]["adjusted_p"] = (
                p if results[name]["support_gate_passed"] else None
            )
    write_json(
        root() / "distance-caliper/results.json",
        {
            "status": "passed",
            "families": results,
            "provenance": provenance(),
            "caliper_mm": 24,
            "multiplicity": "Holm across two ATLAS families; BH across four ReX families; unsupported p=1 placeholders.",
            "query_policy": "Full original predictor target sequence; only evaluated losses filtered.",
        },
    )
    import csv

    with output(root() / "distance-caliper/table43.csv").open("x", newline="") as f:
        fields = [
            "family",
            "pairs",
            "groups",
            "events",
            "signed_distance_mm",
            "signed_distance_ci95",
            "absolute_distance_mm",
            "absolute_distance_ci95",
            "control_cost_percent",
            "control_cost_ci95",
            "baseline_percent",
            "baseline_ci95",
            "adjusted_p",
            "support_gate_passed",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, r in results.items():
            row = {
                "family": name,
                **{
                    k: r[k]
                    for k in ["pairs", "groups", "events", "support_gate_passed"]
                },
                "adjusted_p": r["adjusted_p"],
            }
            if "metrics" in r:
                for src, dst in [
                    ("signed_distance", "signed_distance"),
                    ("absolute_distance", "absolute_distance"),
                    ("R_ctrl_percent", "control_cost"),
                    ("control_minus_pathology_percent_baseline", "baseline"),
                ]:
                    row[dst + ("_mm" if "distance" in dst else "_percent")] = r[
                        "metrics"
                    ][src]["mean"]
                    row[dst + "_ci95"] = r["metrics"][src]["ci95"]
            writer.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run", "analyze"])
    p.add_argument("--worker", type=int, choices=range(32), default=0)
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "run":
        run(args.worker)
    else:
        analyze()


if __name__ == "__main__":
    main()
