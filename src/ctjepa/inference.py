"""Public frozen student encoder for native TAP-JEPA CT inputs.

The checkpoint is loaded with PyTorch's weights-only reader. Images passed to
``encode_cache`` must be the 1 x 1 x 1.5 mm RAS, body-cropped int16 HU arrays
produced by ``ctjepa-prepare``. Use ``encode_nifti`` for an original HU NIfTI.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ctjepa.data.gpu_transforms import prepare_volume
from ctjepa.models.jepa import EncoderBackbone3D
from ctjepa.models.vit3d import MODEL_VARIANTS

PATCH_ZYX = (16, 24, 24)
SPACING_ZYX = (1.5, 1.0, 1.0)


@dataclass
class Encoding:
    tokens: np.ndarray
    mean: np.ndarray
    occupancy: np.ndarray
    grid_indices_zyx: np.ndarray
    rope_coordinates_zyx: np.ndarray
    centers_canonical_zyx: np.ndarray
    crop_start_zyx: np.ndarray
    canonical_affine_xyz: np.ndarray | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, **{k: v for k, v in vars(self).items() if v is not None}
        )


class CTEncoder:
    """Final ViT-B student; token width 768, physical token extent 24 mm."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        self.device = torch.device(device)
        payload = torch.load(
            checkpoint, map_location="cpu", mmap=True, weights_only=True
        )
        config = payload["resolved_config"]
        if (
            config["model"]["variant"] != "vit_b"
            or tuple(config["data"]["patch_size_zyx"]) != PATCH_ZYX
        ):
            raise ValueError("Checkpoint is not the manuscript ViT-B/24 mm encoder")
        if tuple(config["data"]["spacing_xyz"]) != (1.0, 1.0, 1.5):
            raise ValueError(
                "Checkpoint input spacing does not match the source preprocessing"
            )
        self.model = EncoderBackbone3D(
            MODEL_VARIANTS["vit_b"],
            activation_checkpointing=False,
            patch_size_zyx=PATCH_ZYX,
        )
        self.model.load_state_dict(payload["student"], strict=True)
        self.model.requires_grad_(False).eval().to(self.device)

    @torch.inference_mode()
    def encode_cache(
        self,
        image: np.ndarray,
        body: np.ndarray,
        *,
        body_crop_start_zyx=(0, 0, 0),
        canonical_affine_xyz=None,
    ) -> Encoding:
        """Encode one cache array. No augmentation, no extra feature normalization.

        Long scans use the central 480 mm window, matching frozen evaluation.
        ``mean`` is a convenience token mean; manuscript scan classifiers fit
        their documented aggregation heads to ``tokens``.
        """
        if image.dtype != np.int16 or image.ndim != 3 or body.shape != image.shape:
            raise ValueError("Expected matching 3D int16 HU image and body mask")
        if not body.any():
            raise ValueError("Body mask is empty")
        crop = np.asarray(body_crop_start_zyx, dtype=np.int64)
        maximum = np.asarray(PATCH_ZYX) * 20
        crop = crop + np.maximum(0, np.asarray(image.shape) - maximum) // 2
        prepared = prepare_volume(
            torch.as_tensor(image, device=self.device),
            torch.as_tensor(body, device=self.device),
            training=False,
            require_cuda=False,
            patch_size_zyx=PATCH_ZYX,
            spacing_zyx=SPACING_ZYX,
            channel_dtype=torch.bfloat16
            if self.device.type == "cuda"
            else torch.float32,
        )
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            patches = self.model.embed([prepared])
            tokens = self.model.encode(patches)
        array = tokens.float().cpu().numpy()
        grid = patches.grid_coordinates.cpu().numpy().astype(np.int64)
        centers = crop + (grid + 0.5) * np.asarray(PATCH_ZYX) - 0.5
        return Encoding(
            array,
            array.astype(np.float64).mean(axis=0).astype(np.float32),
            patches.occupancy.cpu().numpy(),
            grid,
            patches.coordinates.cpu().numpy(),
            centers,
            crop,
            None if canonical_affine_xyz is None else np.asarray(canonical_affine_xyz),
        )

    def encode_nifti(self, path: str | Path) -> Encoding:
        from ctjepa.preprocessing.inputs import body_crop, prepare_source

        sample = prepare_source(
            {
                "sample_id": "inference",
                "dataset": "custom",
                "image": str(Path(path).resolve()),
            },
            Path("."),
        )
        if sample.manifest_row["qc_status"] != "included":
            raise ValueError(
                f"Source scan failed QC: {sample.manifest_row['qc_flags']}"
            )
        image, body, bbox = body_crop(
            sample.image_zyx,
            sample.body_zyx,
            sample.manifest_row["body_bbox_zyx_exclusive"],
        )
        return self.encode_cache(
            image,
            body,
            body_crop_start_zyx=bbox[:3],
            canonical_affine_xyz=sample.sidecar["affine_ras_for_xyz_array"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--nifti", type=Path)
    source.add_argument(
        "--cache-npz", type=Path, help="NPZ with int16 image and uint8 body arrays"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    encoder = CTEncoder(args.checkpoint, device=args.device)
    if args.nifti:
        result = encoder.encode_nifti(args.nifti)
    else:
        with np.load(args.cache_npz, allow_pickle=False) as data:
            result = encoder.encode_cache(
                data["image"],
                data["body"],
                body_crop_start_zyx=data.get("body_crop_start_zyx", (0, 0, 0)),
                canonical_affine_xyz=data.get("canonical_affine_xyz"),
            )
    result.save(args.output)


if __name__ == "__main__":
    main()
