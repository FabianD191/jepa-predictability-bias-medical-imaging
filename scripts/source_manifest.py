"""Build source JSONL manifests from local publisher images and metadata.

No dataset is downloaded or redistributed. Supply original images, metadata and
optional annotations; the hashed manuscript cohort selects the manuscript scans.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from ctjepa.preprocessing.cli import identifier_hash, manuscript_membership


def csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(
            f, delimiter="\t" if Path(path).suffix == ".tsv" else ","
        )


def xlsx_rows(path):
    """Read the publisher's first-sheet report split without loading report text into output."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

    def column(reference):
        result = 0
        for letter in reference.rstrip("0123456789"):
            result = result * 26 + ord(letter.upper()) - ord("A") + 1
        return result - 1

    with ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            with archive.open("xl/sharedStrings.xml") as f:
                for _, item in ElementTree.iterparse(f, events=("end",)):
                    if item.tag == ns + "si":
                        shared.append(
                            "".join(v.text or "" for v in item.iter(ns + "t"))
                        )
                        item.clear()
        headers = None
        with archive.open("xl/worksheets/sheet1.xml") as f:
            for _, item in ElementTree.iterparse(f, events=("end",)):
                if item.tag != ns + "row":
                    continue
                values = {}
                for cell in item.findall(ns + "c"):
                    value = cell.find(ns + "v")
                    if value is not None and value.text is not None:
                        values[column(cell.attrib["r"])] = (
                            shared[int(value.text)]
                            if cell.attrib.get("t") == "s"
                            else value.text
                        )
                if headers is None:
                    headers = [
                        values.get(i, "") for i in range(max(values, default=-1) + 1)
                    ]
                else:
                    yield {key: values.get(i, "") for i, key in enumerate(headers)}
                item.clear()


def images(root):
    result = {}
    for path in root.rglob("*.nii*"):
        if path.name in result:
            raise ValueError(
                f"Duplicate image basename; point --images at images only: {path.name}"
            )
        result[path.name] = path.resolve()
    return result


def ct_rate(args):
    paths = images(args.images)
    metadata = {r["VolumeName"]: r for p in args.metadata for r in csv_rows(p)}
    for name, meta in sorted(metadata.items()):
        match = re.fullmatch(
            r"(train|valid)_([^_]+)_([^_]+)_([^_]+)\.nii(?:\.gz)?", name
        )
        if match is None:
            raise ValueError(f"Invalid CT-RATE VolumeName: {name}")
        split, patient, acquisition, recon = match.groups()
        pid = f"{split}_{patient}"
        scan = f"{pid}_{acquisition}"
        if name not in paths:
            continue
        row = dict(
            dataset="ct_rate",
            sample_id=f"ct_rate__{pid}__{scan}__r{recon}",
            patient_id_native=pid,
            patient_id_global=f"ct_rate__{pid}",
            scan_id=scan,
            reconstruction_id=recon,
            publisher_split="val" if split == "valid" else "train",
            source_split=split,
            image=str(paths[name]),
            body_region="chest",
            contrast_phase="noncontrast",
            manufacturer=meta.get("Manufacturer") or None,
            scanner=meta.get("ManufacturerModelName") or None,
            series_description=meta.get("SeriesDescription") or None,
            has_labels=True,
            metadata={
                "source_volume_name": name,
                "convolution_kernel": meta.get("ConvolutionKernel"),
                "reported_xy_spacing": meta.get("XYSpacing"),
                "reported_z_spacing": meta.get("ZSpacing"),
                "study_date": meta.get("StudyDate"),
            },
        )
        if args.annotations:
            candidates = list(args.annotations.rglob(name))
            if len(candidates) != 1:
                raise ValueError(f"Expected one annotation for {name}")
            row["annotation"] = str(candidates[0].resolve())
        yield row


def atlas(args):
    metadata = {r["BDMAP ID"]: r for p in args.metadata for r in csv_rows(p)}
    for path in sorted(args.images.rglob("ct.nii.gz")):
        case = path.parent.name
        meta = metadata[case]
        raw = meta.get("contrast", "").strip().lower()
        phase = (
            "unknown"
            if not raw
            else "noncontrast"
            if raw in {"none", "noncontrast", "non-contrast", "false", "0"}
            else "contrast"
        )
        row = dict(
            dataset="abdomen_atlas_mini",
            sample_id=f"abdomen_atlas_mini__{case.lower()}",
            patient_id_native=case,
            patient_id_global=f"abdomen_atlas_mini__{case}",
            scan_id=case,
            reconstruction_id="1",
            image=str(path.resolve()),
            body_region="abdomen",
            split_group_kind="case_surrogate_no_patient_id",
            contrast_phase=phase,
            scanner=meta.get("scanner") or None,
            has_labels=True,
            metadata={
                "contrast_phase_raw": meta.get("contrast") or None,
                "reported_spacing": meta.get("spacing") or None,
                "reported_shape": meta.get("shape") or None,
                "age_years": float(meta["age"]) if meta.get("age") else None,
                "sex": meta.get("sex") or None,
            },
        )
        if args.annotations:
            row.update(
                masks=str((args.annotations / case / "segmentations").resolve()),
                annotation_schema=str(args.annotation_schema.resolve()),
            )
        yield row


def merlin(args):
    if args.publisher_splits is None:
        raise ValueError("Merlin requires --publisher-splits reports_final.xlsx")
    splits = {
        r["study id"].casefold(): r.get("Split")
        for r in xlsx_rows(args.publisher_splits)
    }
    metadata = {r["study id"].casefold(): r for p in args.metadata for r in csv_rows(p)}
    for name, path in sorted(images(args.images).items()):
        case = name.removesuffix(".nii.gz").removesuffix(".nii")
        meta = metadata.get(case.casefold(), {})
        contrast = meta.get("contrast", "").strip().lower()
        phase = (
            "contrast"
            if contrast in {"true", "1", "yes"}
            else "noncontrast"
            if contrast in {"false", "0", "no"}
            else "unknown"
        )
        row = dict(
            dataset="merlin",
            sample_id=f"merlin__{case.lower()}",
            patient_id_native=case,
            patient_id_global=f"merlin__{case}",
            scan_id=case,
            reconstruction_id="publisher_largest_slice_count",
            image=str(path),
            publisher_split=splits.get(case.casefold()),
            body_region="abdomen_pelvis",
            split_group_kind="study_surrogate_no_patient_id",
            contrast_phase=phase,
            manufacturer=meta.get("manufacturer") or None,
            scanner=meta.get("manufacturermodelname") or None,
            has_report=case.casefold() in splits,
            has_labels=True,
            metadata={
                "series_selection": "publisher_largest_slice_count_per_exam",
                "contrast_phase_raw": meta.get("phase") or None,
                "reported_kvp": float(meta["kvp"]) if meta.get("kvp") else None,
                "has_acquisition_metadata": bool(meta),
                "reported_slice_thickness_mm": float(meta["slicethickness"])
                if meta.get("slicethickness")
                else None,
                "age_years": float(meta["Age"]) if meta.get("Age") else None,
                "sex": meta.get("Gender") or None,
                "race": meta.get("Race") or None,
            },
        )
        if args.annotations and (args.annotations / case / "segmentations").is_dir():
            row.update(
                masks=str((args.annotations / case / "segmentations").resolve()),
                annotation_schema=str(args.annotation_schema.resolve()),
            )
        yield row


def nlst(args):
    """Select one series per patient/year from TCIA series metadata JSON or TSV."""
    rows = []
    for path in args.metadata:
        if path.suffix == ".json":
            for raw in json.loads(path.read_text()):
                fields = raw.get("SeriesDescription", "").split(",")
                if len(fields) < 7 or fields[1].strip() not in {
                    "OPA",
                    "OSA",
                    "DPA",
                    "DSA",
                }:
                    continue
                try:
                    thickness = float(fields[6])
                except ValueError:
                    continue
                if int(raw["ImageCount"]) <= 50 or not 1 <= thickness <= 5:
                    continue
                rows.append(
                    dict(
                        patient_id=raw["PatientID"],
                        screening_year=fields[0].strip(),
                        study_uid=raw["StudyInstanceUID"],
                        series_uid=raw["SeriesInstanceUID"],
                        image_count=int(raw["ImageCount"]),
                        manufacturer_code=fields[2].strip(),
                        scanner_model_code=fields[3].strip(),
                        kernel=fields[4].strip(),
                        slice_thickness_mm=thickness,
                        series_description=raw["SeriesDescription"],
                    )
                )
        else:
            rows.extend(csv_rows(path))
    soft = {
        "GE": ["STANDARD", "SOFT"],
        "SE": ["B30F", "B40F", "B"],
        "PH": ["A", "B"],
        "TO": ["FC01", "FC02", "FC10"],
    }

    def rank(r):
        preferred = r["kernel"].strip().upper() in soft.get(
            r["manufacturer_code"].strip().upper(), []
        )
        return (
            not preferred,
            float(r["slice_thickness_mm"]),
            -int(r["image_count"]),
            r["series_uid"],
        )

    groups = defaultdict(list)
    for row in rows:
        if int(row["image_count"]) > 50 and 1 <= float(row["slice_thickness_mm"]) <= 5:
            groups[(row["patient_id"], row["screening_year"])].append(row)
    for (patient, year), candidates in sorted(groups.items()):
        r = min(candidates, key=rank)
        series = r["series_uid"]
        series_hash = hashlib.sha256(series.encode("ascii")).hexdigest()[:16]
        # Use the release UID hierarchy. A TSV may override it with image_dir.
        path = Path(
            r.get("image_dir") or args.images / patient / r["study_uid"] / series
        )
        yield dict(
            dataset="nlst",
            sample_id=f"nlst__{patient}__t{int(year)}__s{series_hash}",
            patient_id_native=patient,
            patient_id_global=f"nlst__{patient}",
            scan_id=r["study_uid"],
            reconstruction_id=series,
            timepoint=f"T{int(year)}",
            format="dicom",
            image=str(path.resolve()),
            body_region="chest",
            contrast_phase="noncontrast",
            manufacturer=r.get("manufacturer_code"),
            scanner=r.get("scanner_model_code"),
            series_description=r.get("series_description"),
            metadata={
                "nlst_screening_year": int(year),
                "nlst_series_uid": series,
                "nlst_kernel": r["kernel"],
                "reported_slice_thickness_mm": float(r["slice_thickness_mm"]),
                "nlst_selected_image_count": int(r["image_count"]),
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        choices=["ct_rate", "abdomen_atlas_mini", "merlin", "nlst"],
        required=True,
    )
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--metadata", type=Path, nargs="+", required=True)
    p.add_argument("--annotations", type=Path)
    p.add_argument("--annotation-schema", type=Path, default=None)
    p.add_argument("--publisher-splits", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.annotation_schema is None:
        args.annotation_schema = Path("configs/annotations") / (
            "merlinplus_masks_v1.json"
            if args.dataset == "merlin"
            else "abdomenatlas3mini_masks_v1.json"
        )
    allowed = manuscript_membership()
    rows = [
        r
        for r in {
            "ct_rate": ct_rate,
            "abdomen_atlas_mini": atlas,
            "merlin": merlin,
            "nlst": nlst,
        }[args.dataset](args)
        if identifier_hash(r["sample_id"]) in allowed
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    print(
        json.dumps(
            {"dataset": args.dataset, "records": len(rows), "output": str(args.output)}
        )
    )


if __name__ == "__main__":
    main()
