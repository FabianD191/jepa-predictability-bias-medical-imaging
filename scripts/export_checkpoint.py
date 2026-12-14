"""Export a trusted training checkpoint as tensor-only inference artifacts.

The output excludes optimizer state, paths, host information, RNG state and
training logs. Pass --trusted-source only for a checkpoint you created.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export(source: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output}")
    state = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
    config = state["resolved_config"]
    if tuple(config["data"]["patch_size_zyx"]) != (16, 24, 24):
        raise ValueError("Expected the final 24 mm TAP-JEPA patch geometry")
    if config["model"]["variant"] != "vit_b":
        raise ValueError("Expected the manuscript's ViT-B encoder")
    data_keys = (
        "patch_size_zyx",
        "spacing_xyz",
        "maximum_extent_mm",
        "rope_unit_mm",
        "affine_convention",
        "augmentation",
        "alpha",
        "patient_cap",
        "epoch_presentations",
        "token_budget",
        "maximum_volumes",
    )
    clean_config = {
        "model": dict(config["model"]),
        "data": {key: config["data"][key] for key in data_keys},
        "mask": dict(config["mask"]),
        "optim": dict(config["optim"]),
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"format": "tap-jepa-release-v1", "artifacts": {}}
    groups = {
        "tap-jepa-encoder.pt": ("student",),
        "tap-jepa-full.pt": ("student", "teacher", "teacher_output_norm", "predictor"),
    }
    for filename, keys in groups.items():
        payload = {
            "format": "tap-jepa-weights-v1",
            "resolved_config": clean_config,
            **{
                key: {
                    name: value.detach().cpu().contiguous().clone()
                    for name, value in state[key].items()
                }
                for key in keys
            },
        }
        destination = output / filename
        temporary = destination.with_suffix(".partial")
        torch.save(payload, temporary)
        # Exercise the safe reader and compare every tensor before publishing.
        reread = torch.load(temporary, map_location="cpu", mmap=True, weights_only=True)
        for key in keys:
            if reread[key].keys() != state[key].keys():
                raise AssertionError(f"Changed state keys in {key}")
            for name, value in state[key].items():
                if not torch.equal(value, reread[key][name]):
                    raise AssertionError(f"Changed tensor: {key}.{name}")
        temporary.replace(destination)
        manifest["artifacts"][filename] = {
            "sha256": sha256(destination),
            "bytes": destination.stat().st_size,
            "state_keys": list(keys),
        }
        del reread, payload
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trusted-source", action="store_true", required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
