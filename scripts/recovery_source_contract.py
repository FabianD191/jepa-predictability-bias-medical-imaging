"""Freeze the source cohort and geometry for hidden-token recovery extraction."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.exposure_replay import FOUNDATION, REGIONS
from scripts.recovery_extract_helpers import REX_ANATOMY_V2
from scripts.recovery_helpers import (
    CATEGORIES,
    CONTRACT,
    FORMAT,
    LEGACY_BITS,
    PARTS,
    REPO,
    atomic_json,
    category,
    eligible,
    read_rows,
    record,
    require,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/tap-jepa-full.pt")
    )
    args = parser.parse_args()
    require(not CONTRACT.exists(), f"Contract already exists: {CONTRACT}")
    datasets = {}
    for ds in PARTS:
        manifest_path = FOUNDATION / ds / "cache_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        shards = {}
        categories = Counter()
        for i, entry in enumerate(manifest["files"]["scans"]):
            inputs = {
                kind: record(
                    FOUNDATION
                    / ds
                    / "parts"
                    / Path(manifest["files"][kind][i]["path"]).name
                )
                for kind in ("scans", "entities")
            }
            inputs["regions"] = record(REGIONS / ds / "parts" / f"part-{i:04d}.parquet")
            scans = {
                r["sample_id"]: r
                for r in read_rows(inputs["scans"]["path"])
                if ds == "rex" or r["unseen_cv_eligible"]
            }
            entities = [
                r for r in read_rows(inputs["entities"]["path"]) if eligible(r, ds)
            ]
            pairs = {
                r["entity_id"]
                for r in read_rows(inputs["regions"]["path"])
                if ds == "atlas" or r.get("has_pu_match")
            }
            selected = {}
            for entity in entities:
                sid, cat = entity["sample_id"], category(entity, ds)
                if sid not in scans or cat not in CATEGORIES[ds]:
                    continue
                item = selected.setdefault(
                    sid,
                    {
                        "broad_entities": [],
                        "legacy_entities": [],
                        "group_id": entity[
                            "study_group_id" if ds == "atlas" else "patient_id"
                        ],
                        "outer_fold": int(
                            entity[
                                "unseen_outer_fold" if ds == "atlas" else "outer_fold"
                            ]
                        ),
                    },
                )
                item["broad_entities"].append(entity["entity_id"])
                categories[cat] += 1
                # The fixed reference-extra pool uses matched kidney/liver or ReX
                # support to avoid changing the anatomy sampling distribution.
                if (
                    entity["tokens_overlapping"] > 0
                    and entity["entity_id"] in pairs
                    and (1 << CATEGORIES[ds].index(cat)) & LEGACY_BITS[ds]
                ):
                    item["legacy_entities"].append(entity["entity_id"])
            if ds == "rex":
                inputs["anatomy"] = record(
                    REX_ANATOMY_V2 / "parts" / f"part-{i:04d}.parquet"
                )
            shards[str(i)] = {"inputs": inputs, "scans": selected}
        datasets[ds] = {
            "manifest": record(manifest_path),
            "shards": shards,
            "broad_source_entities": dict(categories),
            "broad_scan_count": sum(len(s["scans"]) for s in shards.values()),
        }
    code = [
        REPO / "scripts" / name
        for name in (
            "recovery_source_contract.py",
            "recovery_features.py",
            "recovery_helpers.py",
        )
    ]
    atomic_json(
        CONTRACT,
        {
            "format": FORMAT,
            "status": "frozen_before_recovery_extraction",
            "checkpoint": record(args.checkpoint),
            "code_files": [record(p) for p in code],
            "datasets": datasets,
            "extraction": {
                "mask_replays": 8,
                "include_intensity": True,
                "crop_seed_namespace": "ctjepa-e3c-crop-v1",
                "mask_seed_namespace": "ctjepa-e3c-mask-v1",
                "reference_extras": "48 seeded anatomy-stratified extras, using the fixed matched-support pool where available",
            },
        },
    )
    print(CONTRACT)


if __name__ == "__main__":
    main()
