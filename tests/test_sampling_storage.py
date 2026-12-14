"""Repacking files must not change the scientific sampling schedule."""

from dataclasses import replace

from ctjepa.data.sampler import AcquisitionScheduleSampler, SourceRecord


def test_sampling_order_survives_repacked_storage():
    source = [
        SourceRecord(
            sample_id=f"scan-{i}",
            dataset="atlas" if i < 8 else "merlin",
            acquisition_id=f"acquisition-{i}",
            patient_id_global=f"patient-{i}",
            reconstruction_id="1",
            shard_path=f"old-{i // 3}.bin",
            byte_offset=i * 100,
            byte_length=100,
            shape_zyx=(32, 48, 48),
            estimated_tokens=8,
        )
        for i in range(16)
    ]
    repacked = [
        replace(
            row,
            shard_path=f"new-{i % 2}.bin",
            byte_offset=i * 200,
            schedule_shard=row.shard_path,
        )
        for i, row in enumerate(source)
    ]
    for epoch in (0, 1, 239):
        expected = AcquisitionScheduleSampler(
            source, seed=20260729, epoch_presentations=20
        ).schedule(epoch)
        actual = AcquisitionScheduleSampler(
            repacked, seed=20260729, epoch_presentations=20
        ).schedule(epoch)
        assert [(x.entry_id, x.sample_id) for x in expected] == [
            (x.entry_id, x.sample_id) for x in actual
        ]
        assert [x.shard_path for x in expected] != [x.shard_path for x in actual]
