"""Check ReX UMAP populations, overlay alignment and deterministic subsampling."""

from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import prepare_rex_umap as umap


@pytest.fixture
def umap_inputs(tmp_path, monkeypatch):
    token_root = tmp_path / "lung-tokens"
    token_root.mkdir()
    mil = tmp_path / "mil"
    (mil / "rex").mkdir(parents=True)
    # Control order differs from lexical order; positive order comes from the NPZ.
    scans = ["rex_b", "ct_b", "rex_a", "ct_a", "few", "missing", "unlabelled"]
    features, rows = {}, []
    for scan_index, sample_id in enumerate(scans):
        n = 3 if sample_id == "few" else 6
        features[sample_id] = np.column_stack(
            [scan_index * 100 + np.arange(n), np.arange(n) * 0.25]
        ).astype(np.float32)
        for token in range(n):
            rows.append(
                {
                    "sample_id": sample_id,
                    "cohort": "ct_rate" if sample_id.startswith("ct_") else "rex",
                    "token": token,
                    "lung_fill": 0.0 if token == 0 else 0.5,
                    "side": "left" if token < 3 else "right",
                    "u_z": float(token),
                    "u_y": float(scan_index),
                    "u_x": float(-token),
                }
            )
    table = pa.Table.from_pylist(rows)
    # Write shards in reverse order and split within a scan to exercise grouping.
    pq.write_table(table.slice(4), token_root / "shard-001.parquet")
    pq.write_table(table.slice(0, 4), token_root / "shard-000.parquet")
    pq.write_table(table.slice(0, 0), token_root / "shard-002.parquet")
    np.savez(
        mil / "rex/predictions.npz",
        sample_ids=["rex_a", "rex_b", "few", "missing", "unlabelled", "absent"],
        group_ids=["a", "b", "c", "d", "e", "f"],
        label_names=["2a", "2b", "2c", "2d"],
        labels=[[1, 0, 1, 0], [0, 1, 1, 0], [1] * 4, [1] * 4, [-1] * 4, [1] * 4],
    )

    class Pack:
        def __init__(self, path):
            self.cohort = "rex" if path == umap.REX_PACK else "ct_rate"

        def __contains__(self, sample_id):
            cohort = "ct_rate" if sample_id.startswith("ct_") else "rex"
            return (
                sample_id in features
                and sample_id != "missing"
                and cohort == self.cohort
            )

        def tokens(self, sample_id):
            return features[sample_id]

    def region(sample_id, family):
        return SimpleNamespace(fill=np.array([0.0, 0.2, 0.0, 0.4, 0.0, 0.0]))

    def store(path):
        return SimpleNamespace(lesion_region=region)

    monkeypatch.setattr(umap, "TOKEN_ROOT", token_root)
    monkeypatch.setattr(umap, "MIL", mil)
    monkeypatch.setattr(umap, "EmbeddingPack", Pack)
    monkeypatch.setattr(umap, "RexRegionStore", store)
    return SimpleNamespace(
        token_root=token_root,
        mil=mil,
        pack=Pack,
        store=store,
        features=features,
        scans=scans,
    )


@pytest.mark.parametrize("cap", [7, 12000])
@pytest.mark.parametrize("seed", [20260909, 42])
def test_umap_inputs_keep_population_and_aligned_overlays(
    umap_inputs, tmp_path, cap, seed
):
    output = tmp_path / "out"
    umap.run(Namespace(output=output, export_umap=cap, seed=seed))
    assert {p.name for p in output.iterdir()} == {
        f"rex_state_umap_{family}.npz" for family in ("2a", "2b", "2c")
    }
    positives = {"2a": ["rex_a"], "2b": ["rex_b"], "2c": ["rex_a", "rex_b"]}
    for family, positive in positives.items():
        expected = {key: [] for key in ("encoder", "state", "fill", "side", "u")}
        for sample_id in positive + ["ct_b", "ct_a"]:
            scan_index = umap_inputs.scans.index(sample_id)
            for token in range(1, 6):
                fill = (
                    {1: 0.2, 3: 0.4}.get(token, 0.0) if sample_id in positive else 0.0
                )
                expected["encoder"].append(umap_inputs.features[sample_id][token])
                expected["state"].append(2 if fill > 0 else int(sample_id in positive))
                expected["fill"].append(fill)
                expected["side"].append("left" if token < 3 else "right")
                expected["u"].append([token, scan_index, -token])
        count = len(expected["state"])
        chosen = np.random.default_rng(seed).choice(
            count, min(cap, count), replace=False
        )
        with np.load(output / f"rex_state_umap_{family}.npz") as actual:
            assert set(actual.files) == set(expected)
            for key, values in expected.items():
                np.testing.assert_array_equal(actual[key], np.asarray(values)[chosen])
