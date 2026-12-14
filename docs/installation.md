# Installation

Use Python 3.11 and run commands from the repository root. Separate environments retain the numerical dependencies used for preprocessing and model execution. The optional package extras can be combined, but use the pinned environments below for manuscript reproduction.

```bash
python3.11 -m venv .venv-preprocess
.venv-preprocess/bin/pip install -r requirements/preprocessing.txt
.venv-preprocess/bin/pip install --no-deps -e .

python3.11 -m venv .venv-model
.venv-model/bin/pip install -r requirements/model.txt
.venv-model/bin/pip install --no-deps -e .
```

Use `source .venv-preprocess/bin/activate` for source-data preparation and `source .venv-model/bin/activate` for training, encoding and evaluation. Use `deactivate` before switching environments.

The production model stack uses PyTorch 2.7.1 with CUDA 12.8. For production GPU execution, install FlashAttention in the model environment with a compatible CUDA toolkit:

```bash
pip install --no-build-isolation flash-attn==2.7.3
```

CPU inference and the focused tests use PyTorch attention without FlashAttention:

```bash
python -m pytest -q
```

The tests generate synthetic inputs and do not require datasets or pretrained weights. See [data preparation](data.md) for the next step.
