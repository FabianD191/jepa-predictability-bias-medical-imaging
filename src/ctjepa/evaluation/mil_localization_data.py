"""Readers that align frozen spatial annotations with production token rows."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from ctjepa.evaluation.mil_localization import TokenRegion, dense_region
from ctjepa.evaluation.spatial_foundation import (
    CANONICAL_SPACING_ZYX,
    EvaluationTokenGrid,
    from_array_bytes,
    rle_decode,
    rle_decode_labels,
    token_overlap,
)
from ctjepa.evaluation.token_label_cache import TokenLabelCache

REX_CATEGORIES = (
    "1a",
    "1b",
    "1c",
    "1d",
    "1e",
    "1f",
    "2a",
    "2b",
    "2c",
    "2d",
    "2e",
    "2f",
    "2g",
    "2h",
)
REX_CATEGORY_NAMES = {
    "1a": "bronchial wall thickening",
    "1b": "bronchiectasis",
    "1c": "emphysema",
    "1d": "septal thickening/reticulation",
    "1e": "micronodules/tree-in-bud",
    "1f": "other non-focal",
    "2a": "linear opacity/scarring/fibrosis",
    "2b": "atelectasis/consolidation",
    "2c": "ground-glass opacity",
    "2d": "pulmonary nodules/masses",
    "2e": "pleural effusion/thickening",
    "2f": "honeycombing",
    "2g": "pneumothorax",
    "2h": "other focal",
}
ATLAS_CLASSES = (
    "liver_lesion",
    "pancreatic_lesion",
    "kidney_lesion",
    "colon_lesion",
)
ATLAS_PARENT_ORGANS = {
    "liver_lesion": ("liver",),
    "pancreatic_lesion": ("pancreas",),
    "kidney_lesion": ("kidney_left", "kidney_right"),
    "colon_lesion": ("colon",),
}


# Only mappings defensible from the 15-class common token-anatomy cache are
# included.  Pleural findings use lung tokens as an explicit proxy because no
# pleural segmentation exists; they are never described as pleura localization.
CT_RATE_ANATOMY: dict[str, tuple[str, tuple[str, ...], str]] = {
    "Hiatal hernia": (
        "stomach_or_esophagus",
        ("stomach", "esophagus"),
        "relevant-organ proxy",
    ),
    "Emphysema": ("lungs", ("lung_left", "lung_right"), "relevant organ"),
    "Atelectasis": ("lungs", ("lung_left", "lung_right"), "relevant organ"),
    "Lung nodule": ("lungs", ("lung_left", "lung_right"), "relevant organ"),
    "Lung opacity": ("lungs", ("lung_left", "lung_right"), "relevant organ"),
    "Pulmonary fibrotic sequela": (
        "lungs",
        ("lung_left", "lung_right"),
        "relevant organ",
    ),
    "Pleural effusion": (
        "lung_region_proxy",
        ("lung_left", "lung_right"),
        "lung proxy; pleura unavailable",
    ),
    "Mosaic attenuation pattern": (
        "lungs",
        ("lung_left", "lung_right"),
        "relevant organ",
    ),
    "Peribronchial thickening": (
        "lung_region_proxy",
        ("lung_left", "lung_right"),
        "lung proxy; bronchial tree unavailable",
    ),
    "Consolidation": ("lungs", ("lung_left", "lung_right"), "relevant organ"),
    "Bronchiectasis": ("lungs", ("lung_left", "lung_right"), "relevant organ"),
    "Interlobular septal thickening": (
        "lungs",
        ("lung_left", "lung_right"),
        "relevant organ",
    ),
}

MERLIN_ANATOMY: dict[str, tuple[str, tuple[str, ...], str]] = {
    "renal_hypodensities": (
        "kidneys",
        ("kidney_left", "kidney_right"),
        "relevant organs",
    ),
    "pancreatic_atrophy": ("pancreas", ("pancreas",), "relevant organ"),
    "renal_cyst": ("kidneys", ("kidney_left", "kidney_right"), "relevant organs"),
    "atelectasis": ("lungs", ("lung_left", "lung_right"), "relevant organs"),
    "abdominal_aortic_aneurysm": ("aorta", ("aorta",), "relevant organ"),
    "hiatal_hernia": (
        "stomach_or_esophagus",
        ("stomach", "esophagus"),
        "relevant-organ proxy",
    ),
    "splenomegaly": ("spleen", ("spleen",), "relevant organ"),
    "hepatomegaly": ("liver", ("liver",), "relevant organ"),
    "atherosclerosis": ("aorta", ("aorta",), "aortic proxy for systemic finding"),
    "pleural_effusion": (
        "lung_region_proxy",
        ("lung_left", "lung_right"),
        "lung proxy; pleura unavailable",
    ),
    "hepatic_steatosis": ("liver", ("liver",), "relevant organ"),
    "hydronephrosis": (
        "kidneys",
        ("kidney_left", "kidney_right"),
        "kidney proxy; collecting system unavailable",
    ),
    "bowel_obstruction": ("colon_proxy", ("colon",), "colon-only bowel proxy"),
}


def secondary_anatomy_mapping(
    dataset: str,
) -> dict[str, tuple[str, tuple[str, ...], str]]:
    if dataset == "ct_rate":
        return CT_RATE_ANATOMY
    if dataset == "merlin":
        return MERLIN_ANATOMY
    raise ValueError("secondary anatomy mapping is available only for CT-RATE/Merlin")


def _tables(
    manifest_path: Path | str, kind: str, columns: Sequence[str]
) -> list[dict[str, Any]]:
    manifest = json.loads(Path(manifest_path).read_text())
    rows: list[dict[str, Any]] = []
    for record in manifest["files"][kind]:
        schema = pq.read_schema(record["path"])
        selected = [name for name in columns if name in schema.names]
        rows.extend(pq.read_table(record["path"], columns=selected).to_pylist())
    return rows


def _grid(row: Mapping[str, Any]) -> EvaluationTokenGrid:
    tokens = int(row["token_count"])
    return EvaluationTokenGrid(
        tuple(int(value) for value in row["stage4_crop_bbox_zyx_exclusive"]),
        tuple(int(value) for value in row["token_window_start_zyx"]),
        tuple(int(value) for value in row["token_window_shape_zyx"]),
        tuple(int(value) for value in row["token_padded_shape_zyx"]),
        tuple(int(value) for value in row["token_grid_shape_zyx"]),
        from_array_bytes(row["token_kept_flat_indices_i32"], "<i4"),
        from_array_bytes(row["token_coords_xyz_f32"], "<f4", (tokens, 3)),
        from_array_bytes(row["token_body_occupancy_f32"], "<f4"),
        np.asarray(row["token_extent_mm_xyz"], dtype=np.float32),
    )


def validate_pack_geometry(pack, sample_id: str, grid: EvaluationTokenGrid) -> None:
    if pack.length(sample_id) != len(grid.kept_flat_indices):
        raise RuntimeError(f"{sample_id}: spatial-cache and pack token counts differ")
    if not np.array_equal(
        np.asarray(pack.coords_mm(sample_id), dtype=np.float32), grid.coords_mm_xyz
    ):
        raise RuntimeError(f"{sample_id}: spatial-cache and pack coordinates differ")
    if not np.array_equal(
        np.asarray(pack.token_extent_mm, dtype=np.float32), grid.token_extent_mm_xyz
    ):
        raise RuntimeError(f"{sample_id}: spatial-cache and pack token extents differ")


class RexRegionStore:
    """Exact category findings and thoracic anatomy for the frozen 950 scans."""

    def __init__(self, manifest_path: Path | str) -> None:
        self.manifest_path = Path(manifest_path)
        scans = _tables(
            self.manifest_path,
            "scans",
            (
                "sample_id",
                "patient_id",
                "annotation_scope",
                "exhaustive_validation",
                "stage4_crop_bbox_zyx_exclusive",
                "stage4_crop_shape_zyx",
                "token_grid_shape_zyx",
                "token_window_start_zyx",
                "token_window_shape_zyx",
                "token_padded_shape_zyx",
                "token_extent_mm_xyz",
                "token_count",
                "token_kept_flat_indices_i32",
                "token_coords_xyz_f32",
                "token_body_occupancy_f32",
                "anatomy_crop_rle_starts_i64",
                "anatomy_crop_rle_lengths_i64",
                "anatomy_crop_rle_values_u8",
                "anatomy_labels_json",
            ),
        )
        self.scans = {str(row["sample_id"]): row for row in scans}
        entities = _tables(
            self.manifest_path,
            "entities",
            (
                "entity_id",
                "sample_id",
                "category",
                "canonical_nonempty",
                "crop_voxels",
                "crop_rle_starts_i64",
                "crop_rle_lengths_i64",
                "token_row_ids_i32",
                "tokens_overlapping",
                "equivalent_sphere_diameter_mm",
                "dominant_lobe_label",
            ),
        )
        self.entities: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in entities:
            self.entities[(str(row["sample_id"]), str(row["category"]))].append(row)
        self._grids: dict[str, EvaluationTokenGrid] = {}
        self._organ: dict[tuple[str, str], TokenRegion] = {}

    def metadata(self, sample_id: str) -> dict[str, Any]:
        row = self.scans[sample_id]
        return {
            "group_id": str(row["patient_id"]),
            "annotation_scope": str(row["annotation_scope"]),
            "exhaustive_validation": bool(row["exhaustive_validation"]),
        }

    def grid(self, sample_id: str) -> EvaluationTokenGrid:
        if sample_id not in self._grids:
            self._grids[sample_id] = _grid(self.scans[sample_id])
        return self._grids[sample_id]

    def lesion_region(self, sample_id: str, category: str) -> TokenRegion:
        scan = self.scans[sample_id]
        grid = self.grid(sample_id)
        local = [
            row
            for row in self.entities.get((sample_id, category), ())
            if bool(row.get("canonical_nonempty"))
            and int(row.get("crop_voxels") or 0) > 0
        ]
        entity_rows = [
            from_array_bytes(row.get("token_row_ids_i32") or b"", "<i4")
            for row in local
            if int(row.get("tokens_overlapping") or 0) > 0
        ]
        if not local:
            return TokenRegion(
                np.zeros(len(grid.kept_flat_indices), dtype=np.float64),
                (),
                f"rex_{category}_finding",
            )
        shape = tuple(int(value) for value in scan["stage4_crop_shape_zyx"])
        union = np.zeros(shape, dtype=bool)
        for row in local:
            union |= rle_decode(
                row["crop_rle_starts_i64"], row["crop_rle_lengths_i64"], shape
            )
        rows, fills, _ = token_overlap(union, grid)
        return dense_region(
            len(grid.kept_flat_indices),
            rows,
            fills,
            entity_rows=entity_rows,
            name=f"rex_{category}_finding",
        )

    def lesion_attributes(self, sample_id: str, category: str) -> dict[str, Any]:
        local = self.entities.get((sample_id, category), ())
        represented = [
            row for row in local if int(row.get("tokens_overlapping") or 0) > 0
        ]
        diameters = [
            float(row["equivalent_sphere_diameter_mm"])
            for row in local
            if row.get("equivalent_sphere_diameter_mm") is not None
        ]
        return {
            "annotated_entity_count": len(local),
            "token_represented_entity_count": len(represented),
            "largest_entity_diameter_mm": max(diameters) if diameters else None,
        }

    def _anatomy(self, sample_id: str) -> np.ndarray:
        row = self.scans[sample_id]
        return rle_decode_labels(
            row["anatomy_crop_rle_starts_i64"],
            row["anatomy_crop_rle_lengths_i64"],
            row["anatomy_crop_rle_values_u8"],
            row["stage4_crop_shape_zyx"],
        )

    def organ_region(self, sample_id: str, category: str) -> tuple[TokenRegion, str]:
        if category in {"2e", "2g"}:
            key = "lung_3mm_tolerance_proxy"
            semantics = "3 mm dilated lung support; not a pleural segmentation"
        elif category == "1a":
            key = "lung_plus_trachea_proxy"
            semantics = "lung union plus trachea; bronchial tree unavailable"
        elif category in {"1f", "2h"}:
            key = "lung_descriptive_proxy"
            semantics = "descriptive lung proxy for heterogeneous category"
        else:
            key = "lung_union"
            semantics = "five-lobe union"
        cache_key = (sample_id, key)
        if cache_key not in self._organ:
            anatomy = self._anatomy(sample_id)
            lung = np.isin(anatomy, (10, 11, 12, 13, 14))
            if key == "lung_3mm_tolerance_proxy":
                from scipy import ndimage

                mask = (
                    ndimage.distance_transform_edt(
                        ~lung, sampling=CANONICAL_SPACING_ZYX
                    )
                    <= 3.0
                )
            elif key == "lung_plus_trachea_proxy":
                mask = lung | (anatomy == 16)
            else:
                mask = lung
            grid = self.grid(sample_id)
            rows, fills, _ = token_overlap(mask, grid)
            self._organ[cache_key] = dense_region(
                len(grid.kept_flat_indices), rows, fills, name=key
            )
        return self._organ[cache_key], semantics

    def lesion_bearing_lobe_region(
        self, sample_id: str, category: str
    ) -> tuple[TokenRegion, str]:
        """Union the frozen dominant lesion-bearing lobes for ReX 2a--2d."""
        if category not in {"2a", "2b", "2c", "2d"}:
            raise ValueError("lobe-specific reference is defined only for ReX 2a--2d")
        labels = tuple(
            sorted(
                {
                    int(row["dominant_lobe_label"])
                    for row in self.entities.get((sample_id, category), ())
                    if bool(row.get("canonical_nonempty"))
                    and row.get("dominant_lobe_label") is not None
                    and int(row["dominant_lobe_label"]) in {10, 11, 12, 13, 14}
                }
            )
        )
        key = "lesion_bearing_lobes_" + "_".join(str(value) for value in labels)
        cache_key = (sample_id, key)
        if cache_key not in self._organ:
            anatomy = self._anatomy(sample_id)
            mask = (
                np.isin(anatomy, labels)
                if labels
                else np.zeros_like(anatomy, dtype=bool)
            )
            grid = self.grid(sample_id)
            rows, fills, _ = token_overlap(mask, grid)
            self._organ[cache_key] = dense_region(
                len(grid.kept_flat_indices), rows, fills, name=key
            )
        semantics = (
            "union of TotalSegmentator lobes selected by the frozen dominant-lobe "
            "assignment of every annotated entity in this scan/category"
        )
        return self._organ[cache_key], semantics


class AtlasRegionStore:
    """Exact four-class lesions plus majority-token parent-organ support."""

    def __init__(
        self,
        manifest_path: Path | str,
        anatomy_cache_root: Path | str,
        *,
        wanted_ids: Iterable[str] | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        wanted = None if wanted_ids is None else {str(value) for value in wanted_ids}
        aggregates = _tables(
            self.manifest_path,
            "aggregates",
            (
                "sample_id",
                "lesion_class",
                "component_count",
                "max_diameter_mm",
                "exact_token_overlap_f16",
                "token_count",
            ),
        )
        self.aggregates = {
            (str(row["sample_id"]), str(row["lesion_class"])): row
            for row in aggregates
            if wanted is None or str(row["sample_id"]) in wanted
        }
        entities = _tables(
            self.manifest_path,
            "entities",
            (
                "sample_id",
                "lesion_class",
                "token_row_ids_i32",
                "tokens_overlapping",
            ),
        )
        self.entities: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
        for row in entities:
            sample = str(row["sample_id"])
            if (wanted is None or sample in wanted) and int(
                row["tokens_overlapping"]
            ) > 0:
                self.entities[(sample, str(row["lesion_class"]))].append(
                    from_array_bytes(row["token_row_ids_i32"], "<i4")
                )
        self.anatomy = AnatomyTokenStore(anatomy_cache_root, wanted_ids=wanted)

    def lesion_region(self, sample_id: str, lesion_class: str) -> TokenRegion:
        row = self.aggregates[(sample_id, lesion_class)]
        fill = from_array_bytes(
            row["exact_token_overlap_f16"], "<f2", (int(row["token_count"]),)
        ).astype(np.float64)
        # Class masks are disjoint within the source label map, so the cached sum
        # is the exact category union.  Clip only guards float16 roundoff.
        fill = np.clip(fill, 0.0, 1.0)
        entity_rows = self.entities.get((sample_id, lesion_class), ())
        return dense_region(
            len(fill),
            np.flatnonzero(fill > 0),
            fill[fill > 0],
            entity_rows=entity_rows,
            name=lesion_class,
        )

    def lesion_attributes(self, sample_id: str, lesion_class: str) -> dict[str, Any]:
        row = self.aggregates[(sample_id, lesion_class)]
        return {
            "annotated_entity_count": int(row["component_count"]),
            "token_represented_entity_count": len(
                self.entities.get((sample_id, lesion_class), ())
            ),
            "largest_entity_diameter_mm": float(row["max_diameter_mm"]),
        }

    def organ_region(
        self, sample_id: str, lesion_class: str
    ) -> tuple[TokenRegion, str]:
        organs = ATLAS_PARENT_ORGANS[lesion_class]
        return (
            self.anatomy.region(sample_id, organs, name="_or_".join(organs)),
            "majority-labelled production tokens in the lesion's parent organ(s)",
        )


class AnatomyTokenStore:
    """In-memory index over an existing low-inode majority-organ token cache."""

    def __init__(
        self, root: Path | str, *, wanted_ids: Iterable[str] | None = None
    ) -> None:
        self.root = Path(root)
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.organ_names = tuple(str(value) for value in manifest["organ_names"])
        self.provenance = manifest["provenance"]
        wanted = None if wanted_ids is None else {str(value) for value in wanted_ids}
        cache = TokenLabelCache(
            self.root, organ_names=self.organ_names, provenance=self.provenance
        )
        self.labels = {
            value.sample_id: np.asarray(value.labels, dtype=np.uint8)
            for value in cache.iter_values()
            if wanted is None or value.sample_id in wanted
        }

    def __contains__(self, sample_id: str) -> bool:
        return sample_id in self.labels

    def validate_provenance(
        self, checkpoint_sha256: str, token_extent_mm: Sequence[float]
    ) -> None:
        embedded = self.provenance.get("embedding_provenance", {})
        if embedded.get("checkpoint_sha256") != checkpoint_sha256:
            raise RuntimeError("anatomy cache is bound to a different checkpoint")
        cached_extent = np.asarray(
            self.provenance.get("token_extent_mm", ()), dtype=np.float32
        )
        expected_extent = np.asarray(token_extent_mm, dtype=np.float32)
        if cached_extent.shape != (3,) or not np.array_equal(
            cached_extent, expected_extent
        ):
            raise RuntimeError("anatomy cache token extent differs from the pack")

    def region(
        self, sample_id: str, organs: Sequence[str], *, name: str
    ) -> TokenRegion:
        labels = self.labels[sample_id]
        try:
            values = [self.organ_names.index(organ) + 1 for organ in organs]
        except ValueError as error:
            raise KeyError(f"anatomy cache lacks one of {tuple(organs)}") from error
        support = np.isin(labels, values)
        return dense_region(
            len(labels),
            np.flatnonzero(support),
            np.ones(int(support.sum()), dtype=np.float64),
            name=name,
        )
