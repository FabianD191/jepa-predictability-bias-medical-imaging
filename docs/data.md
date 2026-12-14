# Data preparation

Acquire data directly from the publishers; access agreements and downloads remain with the reader. Keep the source files locally under `data/sources/` or use your own absolute paths.

| Source | Local inputs |
| --- | --- |
| [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/main/dataset) | Original train/valid NIfTI volumes, both metadata CSVs, both abnormality-label CSVs, and released TotalSegmentator v2.7.0 annotation volumes |
| [AbdomenAtlas3.0Mini](https://huggingface.co/datasets/AbdomenAtlas/AbdomenAtlas3.0Mini/tree/main) | `image_only` and `mask_only` archives extracted to case folders; `AbdomenAtlas3.0MiniWithMeta.csv` |
| [Merlin](https://github.com/StanfordMIMI/Merlin) | Released CT NIfTIs, image metadata CSV, `reports_final.xlsx` containing publisher splits, and 30-finding label CSV; optional [MerlinPlus](https://huggingface.co/datasets/AbdomenAtlas/MerlinPlus) structure masks |
| [NLST](https://www.cancerimagingarchive.net/collection/nlst/) | Selected original DICOM series and TCIA series metadata, as described below |
| [ReXGroundingCT](https://huggingface.co/datasets/rajpurkarlab/ReXGroundingCT) | `MICCAI_challenge_dataset.json` and `segmentations/`; images are joined to CT-RATE |
| [RAD-ChestCT](https://cvit.duke.edu/resource/rad-chestct-dataset/) | Publisher CT NPZ files and label CSVs including `Summary_3630.csv` and the three `img{train,valid,test}_Abnormality_and_Location_Labels.csv` tables |

Use the named releases and manuscript cohort, including the original Atlas case identifiers. The cohort verifier checks that the downloaded scans and publisher splits match the manuscript. CT-RATE annotations are required for the spatial and anatomy analyses; Atlas masks are required for Atlas analyses. Training itself uses image/body arrays.

Source pins for the used Hugging Face releases are CT-RATE `deeca4d89e9f978d4d1bccd88a55071ddbb146bb`, AbdomenAtlas3.0Mini `512442a7c19ad08f18d20f020e8183bbb17ae685`, and MerlinPlus `6f4988f5dfbff661092ef066de719e4c3de4a33b`. CT-RATE uses `dataset/train_fixed/` and `dataset/valid_fixed/` images with the matching `dataset/ts_seg/ts_total/` annotations. Preserve these publisher image versions when reconstructing the manuscript inputs.

## Build the source manifest

Activate `.venv-preprocess`. The examples assume extracted publisher layouts; adjust paths to the local download:

```bash
python -m scripts.source_manifest --dataset ct_rate \
  --images data/sources/CT-RATE/images \
  --metadata data/sources/CT-RATE/train_metadata.csv data/sources/CT-RATE/validation_metadata.csv \
  --annotations data/sources/CT-RATE/segmentations --output data/manifests/ct-rate.jsonl

python -m scripts.source_manifest --dataset abdomen_atlas_mini \
  --images data/sources/AbdomenAtlas3.0Mini/image_only \
  --metadata data/sources/AbdomenAtlas3.0Mini/AbdomenAtlas3.0MiniWithMeta.csv \
  --annotations data/sources/AbdomenAtlas3.0Mini/mask_only --output data/manifests/atlas.jsonl

python -m scripts.source_manifest --dataset merlin \
  --images data/sources/Merlin/images --metadata data/sources/Merlin/metadata.csv \
  --publisher-splits data/sources/Merlin/reports_final.xlsx \
  --annotations data/sources/MerlinPlus --output data/manifests/merlin.jsonl

python -m scripts.source_manifest --dataset nlst \
  --images data/sources/NLST --metadata data/sources/NLST/series.json \
  --output data/manifests/nlst.jsonl

cat data/manifests/{ct-rate,atlas,merlin,nlst}.jsonl > data/manifests/sources.jsonl
```

Atlas images use `<case>/ct.nii.gz`; masks use `<case>/segmentations/<structure>.nii.gz`. Merlin images use `<study>.nii.gz`, with corresponding `<study>/segmentations/` folders for masks. Point the CT-RATE image argument only at image folders: duplicate basenames are rejected. Annotation images must match the publisher's image grids; the Merlin adapter preserves its documented same-shape header binding.

For NLST, the JSON is TCIA series metadata with `PatientID`, `StudyInstanceUID`, `SeriesInstanceUID`, `ImageCount`, and the original comma-separated `SeriesDescription`. The adapter selects one reconstruction per patient/screening year: eligible OPA/OSA/DPA/DSA acquisitions, more than 50 slices, thickness 1–5 mm, preferred soft-tissue kernel, thinner slices, larger slice count, then series UID. Store files at `<patient>/<study UID>/<series UID>/`. Alternatively provide a TSV with `patient_id`, `screening_year`, `study_uid`, `series_uid`, `image_count`, `manufacturer_code`, `scanner_model_code`, `kernel`, `slice_thickness_mm`, and optional absolute `image_dir` and `series_description`.

A JSONL record can also be supplied directly. It requires `dataset`, `sample_id` and `image`; the source adapters supply the patient, acquisition, reconstruction and publisher-split fields required for manuscript membership. `image` and `annotation` accept a local NIfTI path or `archive.tar#member`; `format: "dicom"` accepts a directory. `masks` plus `annotation_schema` accepts per-structure binary masks. Preserve source identifiers: grouping and replay seeds depend on them.

## Prepare the data

Run the complete preparation workflow with one command:

```bash
ctjepa-prepare all data/manifests/sources.jsonl --parts 256 --output-root data
```

This filters the source manifest to the manuscript cohort, converts images and annotations, writes model inputs, and verifies membership before making the training indexes available. Completed partitions are reused when the manifest and partition count match. Partition count controls storage and parallel work; it does not change the training schedule.

For cluster execution, submit `ctjepa-prepare run ... --parts 256 --part N --output-root data` independently for each `N` from 0 through 255, then run `ctjepa-prepare finalize --output-root data` once all jobs complete. These are optional partitioned entry points to the same workflow.

| Dataset | QC-included scans | Pretraining scans |
| --- | ---: | ---: |
| NLST | 70,677 | 56,897 |
| CT-RATE | 49,382 | 37,126 |
| Merlin | 25,486 | 12,255 |
| AbdomenAtlas3.0Mini | 9,196 | 7,333 |
| Total | 154,741 | 113,611 |

The output contains `canonical/` (indexed image/body/annotation components), `model-cache/` (model-ready HU/body arrays), `sampling-metadata.parquet`, and `preprocessing-report.json`. The compact bundled cohort ledger stores identifier hashes, membership, source order and logical storage groups; it contains no images or clinical labels. Physical files may be repacked without changing the training schedule. The split is named `manuscript_v1`.

The two cache representations are generated together: canonical arrays retain full spatial alignment and annotations for evaluation; cropped model arrays provide efficient training and encoder input. No separate resampling workflow is required.

Processing preserves HU, RAS orientation and the original operation order: invalid HU handling; clipping to −1024…3071; linear resampling to XYZ `(1,1,1.5)` mm; rounding to int16; body extraction with threshold −500 HU, 3 mm closing, 6 mm erosion, largest connected component and slice filling; then body-box cropping with a **10 mm** margin. ZYX margins are `(7,10,10)` voxels. The native model cache is cropped without a second resampling. Annotation resampling uses nearest-neighbour interpolation. Affines and crop offsets remain available for spatial joins.

For independent data, use a JSONL record with `dataset: "custom"` and `--cohort custom`; these inputs are suitable for inference or separate experiments, not the manuscript cohort checks.

## Evaluation inputs

Place or locally link label CSVs at `data/labels/ct-rate-train.csv`, `ct-rate-valid.csv`, `merlin-findings.csv`, and `atlas-metadata.csv`. Keep ReX at `data/sources/ReXGroundingCT/{MICCAI_challenge_dataset.json,segmentations/}`. Put RAD NPZ files under `data/sources/RAD-ChestCT/images/` and the publisher label CSVs under `data/sources/RAD-ChestCT/labels/`.

RAD uses its own recorded conversion from publisher NPZ volumes; run the `rad-cache` evaluation recipe. ReX masks are bound to the original CT grid before canonicalization by the `spatial` recipe. Neither uses a guessed generic array orientation.

The complete cache requires multiple terabytes; plan storage for both canonical components and model arrays, plus intermediate evaluation features.
