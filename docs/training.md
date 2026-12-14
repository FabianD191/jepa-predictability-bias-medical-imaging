# Training and checkpoint export

Activate `.venv-model` and finish [data preparation](data.md). The production recipe is `configs/pretrain.yaml`; `site/local.yaml` supplies portable paths. Build the fixed online monitoring sample with:

```bash
python -m scripts.build_online_probe --plan data/sampling-metadata.parquet
```

The recipe uses 113,611 pretraining scans, 95,806 acquisition presentations per epoch, square-root dataset sampling, at most two acquisitions per patient, and reconstruction cycling. Logical shard groups and source order are retained independently of preprocessing partition count. The split is deterministic by source group with a group-wide publisher evaluation veto.

The encoder is a 12-layer, 12-head ViT-B of width 768, with three HU windows and ZYX patches `(16,24,24)` at XYZ spacing `(1,1,1.5)` mm. The predictor has six layers, six heads and width 384. EMA teacher outputs use non-affine LayerNorm with epsilon `1e-5`. The loss is per-volume L1 weighted by `0.1 + 0.9 × body occupancy`. Geometry, intensity augmentation and masking are applied during training.

The production budget is 200 main plus 40 cooldown epochs, seed 20260729, peak learning rate `1e-3`, 5% warmup and a cosine schedule over the full budget. Weight decay increases from 0.04 to 0.4 and EMA momentum from 0.9995 to 1.0. The production configuration uses 32 GPUs, 48,000 tokens and at most 16 volumes per GPU microbatch; its measured global batch reference is 467 volumes. Learning-rate/EMA scaling follows the checked-in configuration if GPU count changes.

For a single machine, start with:

```bash
torchrun --standalone --nproc_per_node=4 -m ctjepa.cli.train run.name=manuscript
```

For the 32-GPU recipe, launch the following on each of eight four-GPU nodes, setting the rendezvous host, port and zero-based node rank through the job environment:

```bash
torchrun --nnodes=8 --nproc_per_node=4 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  -m ctjepa.cli.train run.name=manuscript
```

The code does not submit cluster jobs. Checkpoint and log roots default to `outputs/`. `CTJEPA_MODEL_CACHE`, `CTJEPA_SAMPLING_METADATA`, `CTJEPA_CHECKPOINT_ROOT` and `CTJEPA_OUTPUT_ROOT` override the local paths. For an installed wheel, pass `--config-dir /path/to/checkout/configs`.

Training resumes from the run's latest full-state checkpoint by default. Optimizer, EMA, sampler, per-rank RNG and progress state are retained. Use a new run name with `resume=false` to start afresh. World-size changes require the explicit `runtime.allow_world_size_change=true` setting.

For a short integration check on prepared data:

```bash
torchrun --standalone --nproc_per_node=1 -m ctjepa.cli.train \
  run.name=smoke resume=false runtime.max_steps=2 probe.enabled=false \
  data.workers=0 data.maximum_volumes=1 checkpoint.steps=1
```

This checks execution; it is not the production batch size or training budget. The production architecture and native token geometry remain unchanged.

Export a trusted training checkpoint for inference/replay:

```bash
python -m scripts.export_checkpoint outputs/checkpoints/manuscript/production-end-of-cooldown.pt \
  checkpoints --trusted-source
```

If a retained checkpoint has another filename, supply that path instead. The exporter produces `tap-jepa-encoder.pt`, `tap-jepa-full.pt` and `manifest.json`, verifies every model tensor, and removes optimizer/RNG/log/site payloads. The encoder file contains the final student; the full file additionally contains teacher, predictor and target-normalization state. Exported files support inference and analysis; training continuation uses the full-state training checkpoint. Checkpoint files are excluded by `.gitignore`.

## ViT-S training

Train each ViT-S model on four GPUs for 12 epochs (10 main and 2 cooldown) from the same initial weights.

| Arm | Objective | Context parameter | Approximate visible fraction |
| --- | --- | --- | --- |
| A0 | L1 | 0.20 | 16% |
| A1 | L1 | 0.40 | 32% |
| A2 | Half-MSE | 0.20 | 16% |

```bash
for arm in A0 A1 A2; do
  torchrun --standalone --nproc_per_node=4 \
    -m scripts.configuration_train --arm "$arm"
done
```

For [hidden-target recovery](evaluation.md#order-and-outputs), keep each model’s `initial-state.json` alongside `production-end-of-cooldown.pt`. The `configuration_checkpoints` entries in [analysis_checks.json](../configs/evaluation/analysis_checks.json) specify the three checkpoint paths.
