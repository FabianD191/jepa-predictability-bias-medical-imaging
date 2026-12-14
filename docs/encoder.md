# Using the CT encoder

Download `tap-jepa-encoder.pt` from the [Hugging Face model page](https://huggingface.co/fdrexel700/TAP-JEPA) after access approval, or use a locally exported checkpoint. See [checkpoint access](checkpoints.md) for authentication and download instructions.

```python
from ctjepa.inference import CTEncoder

encoder = CTEncoder("checkpoints/tap-jepa-encoder.pt", device="cuda")
encoded = encoder.encode_nifti("scan.nii.gz")  # original CT in HU, with a valid affine
print(encoded.tokens.shape)  # (N retained tokens, 768)
print(encoded.mean.shape)  # (768,)
```

Equivalent command:

```bash
ctjepa-encode --checkpoint checkpoints/tap-jepa-encoder.pt \
  --nifti scan.nii.gz --device cuda --output outputs/scan-tokens.npz
```

NIfTI inference requires the image-preprocessing dependencies in `requirements/model.txt`; DICOM conversion runs first in the preprocessing environment. CPU inference uses `--device cpu` and FP32 arithmetic. GPU inference uses BF16 autocast. No training augmentations are applied.

The API canonicalizes and body-crops the image through the same numerical functions used by preprocessing. Each axis is centrally capped at 480 mm, then end-padded to complete patches. Three HU channels use windows `[-1350,150]`, `[-160,240]` and `[-500,1300]`. Empty-body tokens are discarded. Long scans therefore yield a central field of view.

`Encoding` contains:

| Field | Meaning |
| --- | --- |
| `tokens` | Final post-normalization student features, `N × 768`, stored as FP32 |
| `mean` | Arithmetic mean of retained tokens, accumulated in FP64 and returned in FP32 |
| `occupancy` | Body fraction of each retained patch |
| `grid_indices_zyx` | Retained token indices on the inference grid |
| `rope_coordinates_zyx` | Coordinates actually supplied to positional encoding |
| `centers_canonical_zyx` | Token-centre voxel coordinates in the full canonical array |
| `crop_start_zyx` | Body crop plus central-window offset in canonical voxels |
| `canonical_affine_xyz` | NIfTI affine mapping canonical XYZ voxel coordinates to RAS millimetres |

To map token centres to physical space, reverse ZYX centres to XYZ and apply the affine. The simple mean is provided for downstream use; manuscript scan classifiers fit their specified aggregation heads to the token sequence.

`encode_cache(image, body, body_crop_start_zyx=..., canonical_affine_xyz=...)` accepts native cached arrays: matching 3D ZYX int16 HU and body mask, RAS orientation and XYZ `(1,1,1.5)` mm spacing. It does **not** resample arbitrary arrays. Supply the original crop offset and affine to retain physical coordinates. `ctjepa-encode --cache-npz ...` expects `image`, `body`, and optional `body_crop_start_zyx`/`canonical_affine_xyz` arrays. `Encoding.save(Path(...))` writes a pickle-free NPZ.
