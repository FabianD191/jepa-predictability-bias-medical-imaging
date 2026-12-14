<p align="center">
  <img src="docs/assets/banner.png" alt="The Predictability Bias of Joint-Embedding Predictive Learning in Medical Imaging — TAP-JEPA model audit. Synthetic CT illustration: visible context predicts a hidden target." width="100%">
</p>

<p align="center">
  <a href="docs/installation.md">Installation</a> ·
  <a href="docs/data.md">Data</a> ·
  <a href="docs/training.md">Training</a> ·
  <a href="docs/encoder.md">Encoder</a> ·
  <a href="docs/evaluation.md">Evaluation</a> ·
  <a href="docs/checkpoints.md">Checkpoints</a>
</p>

Code for **[The Predictability Bias of Joint-Embedding Predictive Learning in Medical Imaging](https://arxiv.org/abs/2610.13237)**, accepted at **ICLR 2027**.

**[Download the pretrained encoder on Hugging Face](https://huggingface.co/fdrexel700/TAP-JEPA).** Request access on the model page and accept the access terms; requests are reviewed manually. See [checkpoint access](docs/checkpoints.md) for download instructions. Obtain datasets directly from their publishers; data and weights are not bundled in this code repository.

## Workflow

| Step | What it produces | Guide |
| --- | --- | --- |
| **Prepare** | Canonical CTs, model input caches and the manuscript split | [Data preparation](docs/data.md) |
| **Train** | Student encoder, EMA teacher and predictor checkpoints | [Training](docs/training.md) |
| **Encode** | Spatial CT tokens and pooled scan representations | [Encoder API](docs/encoder.md) |
| **Evaluate** | Scan readouts, spatial analyses, prediction analyses and figures | [Evaluation recipes](docs/evaluation.md) |

## Get started

Use **Python 3.11**. Follow [installation](docs/installation.md) to create the preprocessing and model environments, then build the source manifest described in [data preparation](docs/data.md).

```bash
# In the preprocessing environment: prepare all partitions and finalize indexes.
ctjepa-prepare all data/manifests/sources.jsonl --parts 256 --output-root data

# In the model environment: inspect the ordered evaluation recipes.
python -m scripts.workflow list
```

Run commands from the repository root. The guides provide the complete training and evaluation commands. Run the synthetic-input tests with `python -m pytest -q` in the model environment.

## Code layout

- `src/ctjepa/` — preprocessing, model, training, inference and reusable evaluation code.
- `scripts/` — data adapters and analysis entry points, invoked as `python -m scripts.NAME`.
- `configs/` — training settings, annotation definitions and evaluation configuration.
- `tests/` — geometry, data loading, model and analysis checks.

## Citation

If you use this code, please cite our ICLR 2027 paper.

```bibtex
@inproceedings{drexel2027predictability,
  title={The Predictability Bias of Joint-Embedding Predictive Learning in Medical Imaging},
  author={Drexel, Fabian and Kainz, Bernhard and Kather, Jakob N. and Rueckert, Daniel and Adams, Lisa C. and Bressem, Keno K. and Bercea, Cosmin I.},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  note={To appear},
  eprint={2610.13237},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2610.13237}
}
```

GitHub citation metadata is also provided in [CITATION.cff](CITATION.cff).

## License

Project code is released under the [MIT license](LICENSE). Datasets retain their publishers' terms. The code license does not grant rights to external datasets or pretrained weights. [NOTICE.md](NOTICE.md) records the RoPE reference.
