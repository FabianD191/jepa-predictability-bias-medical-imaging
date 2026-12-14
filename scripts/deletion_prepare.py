"""Build input-deletion cohorts from MIL predictions and final-layer deletion results."""

from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq

from scripts.evaluation_checks import (
    EXPECTED_C1,
    FAMILIES,
    FOUNDATION,
    PACKS,
    RESULTS,
    load,
    provenance,
    receipt,
    root,
    stable_seed,
    verify,
    write_json,
    write_table,
)


def c1():
    dest = root() / "input-deletion"
    tasks = []
    margins = {}
    inputs = []
    for ds in ["atlas", "rex"]:
        pp = RESULTS / "mil-localization" / ds / "predictions.npz"
        rp = RESULTS / "token-deletion" / ds / "label-route-records.parquet"
        inputs.extend(
            [
                receipt(pp),
                receipt(rp),
                receipt(RESULTS / "mil-localization" / ds / "head.pt"),
                receipt(PACKS[ds] / "index.json"),
            ]
        )
        z = np.load(pp, allow_pickle=False)
        lookup = {str(s): i for i, s in enumerate(z["sample_ids"])}
        names = list(z["label_names"].astype(str))
        expected = [
            r
            for r in pq.read_table(rp).to_pylist()
            if r["class_name"] in FAMILIES[ds]
            and r["lesion_deletion_delta_logit"] is not None
            and np.isfinite(r["lesion_deletion_delta_logit"])
        ]
        needed = {r["sample_id"] for r in expected}
        m = load(FOUNDATION / ds / "cache_manifest.json")
        unions = {}
        if ds == "atlas":
            for f in m["files"]["aggregates"]:
                inputs.append(receipt(f["path"]))
                for r in pq.read_table(
                    f["path"],
                    columns=["sample_id", "lesion_class", "exact_token_overlap_f16"],
                ).to_pylist():
                    if r["sample_id"] in needed and r["lesion_class"] in FAMILIES[ds]:
                        unions[(r["sample_id"], r["lesion_class"])] = np.flatnonzero(
                            np.frombuffer(r["exact_token_overlap_f16"], "<f2") > 0
                        ).tolist()
        else:
            acc = defaultdict(set)
            for f in m["files"]["entities"]:
                inputs.append(receipt(f["path"]))
                for r in pq.read_table(
                    f["path"],
                    columns=[
                        "sample_id",
                        "category",
                        "canonical_nonempty",
                        "crop_voxels",
                        "token_row_ids_i32",
                    ],
                ).to_pylist():
                    if (
                        r["sample_id"] in needed
                        and r["category"] in FAMILIES[ds]
                        and r["canonical_nonempty"]
                        and (r["crop_voxels"] or 0) > 0
                    ):
                        acc[(r["sample_id"], r["category"])].update(
                            np.frombuffer(r["token_row_ids_i32"] or b"", "<i4").tolist()
                        )
            unions = {k: sorted(v) for k, v in acc.items()}
        for cat in FAMILIES[ds]:
            col = names.index(cat)
            y = z["labels"][:, col]
            score = z["scores"][:, col]
            margins[ds + ":" + cat] = float(
                np.median(score[y == 1]) - np.median(score[y == 0])
            )
            assert margins[ds + ":" + cat] > 0
        for r in expected:
            cat = r["class_name"]
            sid = r["sample_id"]
            j = lookup[sid]
            col = names.index(cat)
            ids = unions[(sid, cat)]
            assert (
                len(ids) == r["lesion_region_token_count"]
                and 0 < len(ids) < r["token_count"]
            )
            assert z["labels"][j, col] == 1 and str(z["group_ids"][j]) == str(
                r["group_id"]
            )
            tasks.append(
                {
                    "dataset": ds,
                    "sample_id": sid,
                    "category": cat,
                    "class_index": col,
                    "group_id": str(r["group_id"]),
                    "token_count": r["token_count"],
                    "removed_tokens": len(ids),
                    "drop_ids": ids,
                    "cached_logit": float(z["scores"][j, col]),
                    "cached_logits": z["scores"][j].astype(float).tolist(),
                    "final_delta": r["lesion_deletion_delta_logit"],
                    "margin": margins[ds + ":" + cat],
                }
            )
    counts = Counter(r["dataset"] + ":" + r["category"] for r in tasks)
    assert dict(counts) == EXPECTED_C1
    # Each pilot stratum covers a different geometry: largest scan, largest deletion,
    # small deletion and a stable-hash random member, per dataset, then ensure all families.
    selected = set()
    for ds in ["atlas", "rex"]:
        rr = [r for r in tasks if r["dataset"] == ds]
        for key, reverse in [
            (lambda r: r["token_count"], True),
            (lambda r: r["removed_tokens"] / r["token_count"], True),
            (lambda r: r["removed_tokens"], False),
            (lambda r: stable_seed("rebuttal-c1-pilot", r["sample_id"]), False),
        ]:
            selected.add((ds, sorted(rr, key=key, reverse=reverse)[0]["sample_id"]))
        for cat in FAMILIES[ds]:
            rr = [r for r in tasks if (r["dataset"], r["category"]) == (ds, cat)]
            selected.add(
                (
                    ds,
                    min(
                        rr,
                        key=lambda r: stable_seed(
                            "rebuttal-c1-family-pilot", r["sample_id"]
                        ),
                    )["sample_id"],
                )
            )
    scans = sorted({(r["dataset"], r["sample_id"]) for r in tasks})
    assign = {x: i % 32 for i, x in enumerate(scans)}
    for worker in range(32):
        write_table(
            dest / "prepared" / f"part-{worker:03d}.parquet",
            [r for r in tasks if assign[(r["dataset"], r["sample_id"])] == worker],
            provenance(),
        )
    write_table(
        dest / "pilot-tasks.parquet",
        [r for r in tasks if (r["dataset"], r["sample_id"]) in selected],
        provenance(),
    )
    write_json(
        dest / "prepared.json",
        {
            "status": "passed",
            "provenance": provenance(),
            "counts": counts,
            "margins": margins,
            "unique_scans": len(scans),
            "pilot_scans": len(selected),
            "inputs": inputs,
        },
    )


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    verify()
    c1()


if __name__ == "__main__":
    main()
