"""E2-token: UMAP views of the frozen token representation.

Two questions the probe numbers cannot answer visually.  First, how the fifteen
anatomical structures sit relative to one another in the complete-volume token
space.  Second, for each finding family, whether finding-overlapping tokens form
anything separable from the other tokens of the same organ in the same scans.

Every embedding is reduced to 50 principal components before UMAP, which is the
usual guard against the neighbour graph being dominated by noise directions in a
768-dimensional space, and keeps the run tractable.  Tokens are subsampled per
class with a fixed seed; the caption records how many.

The pathology panels use exactly the rows the probe uses, so a visually
inseparable panel and a low skill are the same fact seen twice rather than two
independent observations.
"""

from __future__ import annotations

import json

import matplotlib
import numpy as np
from sklearn.decomposition import PCA

matplotlib.use("Agg")


from ctjepa.evaluation.mil_localization_data import AnatomyTokenStore
from ctjepa.evaluation.pack import EmbeddingPack

from scripts.token_state import ANATOMY
from scripts.token_state import MIL as MIL
from scripts.token_state import PACKS as PACKS

BACKGROUND = 0


GROUPS = [
    (
        "Thorax",
        [("lung_left", "#08519c"), ("lung_right", "#4292c6"), ("esophagus", "#9ecae1")],
    ),
    ("Hepatobiliary", [("liver", "#005a32"), ("spleen", "#74c476")]),
    (
        "Renal",
        [
            ("kidney_left", "#3f007d"),
            ("kidney_right", "#6a51a3"),
            ("adrenal_gland_left", "#9e9ac8"),
            ("adrenal_gland_right", "#cbc9e2"),
        ],
    ),
    (
        "Gastrointestinal",
        [("stomach", "#543005"), ("duodenum", "#a6611a"), ("colon", "#dfc27d")],
    ),
    (
        "Unpaired",
        [("pancreas", "#e7298a"), ("aorta", "#d62728"), ("bladder", "#252525")],
    ),
]


COLOUR = {name: colour for _, members in GROUPS for name, colour in members}


def _embed(features: np.ndarray, seed: int, neighbours: int = 30) -> np.ndarray:
    import umap

    components = min(50, features.shape[1], features.shape[0] - 1)
    reduced = PCA(n_components=components, random_state=seed).fit_transform(features)
    return umap.UMAP(
        n_neighbors=neighbours, min_dist=0.1, random_state=seed, metric="cosine"
    ).fit_transform(reduced)


def _anatomy_points(args):
    archive = np.load(MIL / "atlas" / "predictions.npz", allow_pickle=True)
    sample_ids = [str(v) for v in archive["sample_ids"]]
    store = AnatomyTokenStore(ANATOMY, wanted_ids=sample_ids)
    names = json.loads((ANATOMY / "manifest.json").read_text())["organ_names"]
    pack = EmbeddingPack(PACKS["atlas"])
    rng = np.random.default_rng(args.seed)
    buckets: dict[int, list[np.ndarray]] = {}
    for sample_id in sample_ids:
        if sample_id not in pack or sample_id not in store.labels:
            continue
        labels = np.asarray(store.labels[sample_id])
        tokens = np.asarray(pack.tokens(sample_id), dtype=np.float32)
        if labels.shape[0] != tokens.shape[0]:
            continue
        for value in np.unique(labels):
            if value == BACKGROUND or value - 1 >= len(names):
                continue
            rows = np.flatnonzero(labels == value)
            if rows.size > args.per_scan:
                rows = rng.choice(rows, args.per_scan, replace=False)
            buckets.setdefault(int(value), []).append(tokens[rows])
        if (
            sum(sum(len(b) for b in v) for v in buckets.values())
            > args.per_class * len(names) * 3
        ):
            break
    features, colours = [], []
    for value, blocks in sorted(buckets.items()):  # value v denotes names[v - 1]
        stacked = np.concatenate(blocks)
        if stacked.shape[0] > args.per_class:
            stacked = stacked[
                rng.choice(stacked.shape[0], args.per_class, replace=False)
            ]
        features.append(stacked)
        colours.append(np.full(stacked.shape[0], value))
    features, colours = np.concatenate(features), np.concatenate(colours)
    print(f"anatomy UMAP on {features.shape[0]} tokens", flush=True)
    return _embed(features, args.seed), colours, names
