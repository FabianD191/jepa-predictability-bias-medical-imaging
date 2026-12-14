import argparse
import json

import nibabel as nib
import numpy as np
import pyarrow.parquet as pq
import pytest
from ctjepa.data.split_policy import split_plan_info
from ctjepa.data.stage3 import Stage3Corpus
from ctjepa.data.stage4 import read_record
from ctjepa.preprocessing.cli import finalize, main, prepare
from ctjepa.preprocessing.inputs import body_crop


def test_physical_margin_is_seven_z_and_ten_xy_voxels():
    image = np.zeros((80, 100, 120), dtype=np.int16)
    body = np.zeros_like(image, dtype=np.uint8)
    body[20:60, 25:75, 30:90] = 1
    cropped, mask, bbox = body_crop(image, body, [20, 25, 30, 60, 75, 90])
    assert bbox == [13, 15, 20, 67, 85, 100]
    assert cropped.shape == (54, 70, 80)
    assert mask.sum() == body.sum()


@pytest.mark.parametrize("mode", ["partitioned", "all"])
def test_source_to_training_cache_and_patient_veto(tmp_path, mode):
    # Asymmetric body, reversed X affine and non-cubic voxel geometry.
    data = np.full((128, 128, 80), -1000, dtype=np.int16)
    data[20:100, 25:105, :] = 40
    affine = np.diag([-1.2, 1.2, 1.5, 1.0])
    affine[0, 3] = 160
    source = tmp_path / "ct.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), source)
    rows = [
        {
            "sample_id": f"scan_{i}",
            "dataset": "custom",
            "image": str(source),
            "patient_id_global": "patient_a",
            "split_group_id": "patient_a",
            "publisher_split": "val" if i == 1 else "train",
        }
        for i in range(2)
    ]
    manifest = tmp_path / "source.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    args = argparse.Namespace(
        manifest=manifest,
        source_root=tmp_path,
        output_root=tmp_path / "cache",
        cohort="custom",
        parts=2,
        part=0,
    )
    if mode == "partitioned":
        for part in range(args.parts):
            args.part = part
            prepare(args)
        finalize(args)
    else:
        command = [
            "all",
            str(manifest),
            "--output-root",
            str(args.output_root),
            "--cohort",
            "custom",
            "--parts",
            "2",
        ]
        main(command)
        # A completed run can be resumed without altering records or membership.
        main(command)
    assert (
        split_plan_info(args.output_root / "sampling-metadata.parquet")[
            "split_policy_id"
        ]
        == "manuscript_v1"
    )
    plan = pq.read_table(args.output_root / "sampling-metadata.parquet").to_pylist()
    assert len(plan) == 2 and not any(r["corrected_pretrain"] for r in plan)
    corpus = Stage3Corpus(args.output_root / "canonical")
    entries = corpus.entries([r["sample_id"] for r in rows], ["img", "body"])
    index = pq.read_table(args.output_root / "model-cache/index.parquet").to_pylist()
    lookup = {r["sample_id"]: r for r in plan}
    for row in index:
        image = corpus.read_array(entries[row["sample_id"], "img"], verify_sha256=True)
        body = corpus.read_array(entries[row["sample_id"], "body"], verify_sha256=True)
        a, b, bbox = body_crop(
            image, body, lookup[row["sample_id"]]["body_bbox_zyx_exclusive"]
        )
        got_a, got_b, header = read_record(
            args.output_root / "model-cache" / row["shard_path"],
            row["byte_offset"],
            row["byte_length"],
        )
        np.testing.assert_array_equal(a, got_a)
        np.testing.assert_array_equal(b, got_b)
        assert header["crop_bbox_zyx_exclusive_on_resampled_grid"] == bbox
