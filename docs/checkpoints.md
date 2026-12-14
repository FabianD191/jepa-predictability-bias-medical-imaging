# Checkpoint access

The final TAP-JEPA student encoder is distributed through **[fdrexel700/TAP-JEPA on Hugging Face](https://huggingface.co/fdrexel700/TAP-JEPA)**. Sign in, review the model card and access terms, and submit an access request.

After approval, download `tap-jepa-encoder.pt` from the model page's Files tab, or use the Hugging Face client in your local environment:

```bash
python -m pip install -U huggingface_hub
hf auth login
hf download fdrexel700/TAP-JEPA tap-jepa-encoder.pt --local-dir checkpoints
```

Authenticate with your own read-capable Hugging Face token. For reproducible deployments, add `--revision COMMIT_SHA` using the model repository revision you tested. The model repository also provides `manifest.json` and `SHA256SUMS` for file verification.

```python
from huggingface_hub import hf_hub_download
from ctjepa.inference import CTEncoder

checkpoint = hf_hub_download(
    repo_id="fdrexel700/TAP-JEPA",
    filename="tap-jepa-encoder.pt",
)
encoder = CTEncoder(checkpoint, device="cuda")
```

The hosted file contains only the final student encoder and inference configuration. It does not contain training data, optimizer/RNG state, the EMA teacher, predictor, fitted downstream heads, or intermediate checkpoints. Use the [encoder API](encoder.md) for token and mean-pooled features. This is a research representation model; it does not directly output diagnoses or segmentation masks.

The teacher/predictor analyses require `tap-jepa-full.pt` from [local training/export](training.md). ViT-S recovery uses the [three ViT-S training checkpoints](training.md#vit-s-training).

The MIT code licence is separate from the model access terms and source-dataset agreements. Follow the terms shown on the model page; model access does not grant access to any underlying dataset. Acquire datasets from their publishers as described in [data preparation](data.md).

Keep downloaded weights under `checkpoints/` or `outputs/`, which are ignored by Git. The two compressed cohort ledgers bundled with this code contain hashes and protocol membership metadata only.
