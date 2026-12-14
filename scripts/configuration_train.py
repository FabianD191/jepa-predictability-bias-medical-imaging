"""Train the three fixed ViT-S configurations from identical initial weights."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from ctjepa.training.loss import ForegroundJEPALoss, LossOutput
from ctjepa.utils.distributed import destroy_distributed
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


class AblationLoss(ForegroundJEPALoss):
    def __init__(self, beta=0.1, objective="l1"):
        super().__init__(beta)
        assert objective in ("l1", "half_mse")
        self.objective = objective
        self.diagnostics = {}

    def forward(self, output):
        if self.objective == "l1":
            result = super().forward(output)  # exact original path/precision
        error = output.predictions.float() - output.teacher_targets.detach().float()
        absolute = error.detach().abs().mean(-1)
        squared = 0.5 * error.square().mean(-1)
        costs = []
        absolute_costs = []
        modes = {}
        offset = 0
        for length, mode in zip(output.target_lengths, output.target_modes):
            weights = (
                self.beta
                + (1 - self.beta)
                * output.target_occupancy[offset : offset + length].float()
            )
            # Same per-volume occupancy normalization as the production loss.
            weights = weights / weights.mean().clamp_min(1e-12)
            value = (squared[offset : offset + length] * weights).sum() / weights.sum()
            costs.append(value)
            absolute_costs.append(
                (absolute[offset : offset + length] * weights).sum() / weights.sum()
            )
            modes.setdefault(mode, []).append(value)
            offset += length
        assert offset == len(error)
        costs = torch.stack(costs)
        if self.objective == "half_mse":
            result = LossOutput(
                costs.mean(),
                {k: torch.stack(v).mean() for k, v in modes.items()},
                costs,
            )
        self.diagnostics = {
            "diagnostic/l1_fp32": torch.stack(absolute_costs).mean().detach(),
            "diagnostic/half_mse_fp32": costs.mean().detach(),
        }
        return result


ARMS = {
    "A0": ("l1-context16", 0.20, "l1"),
    "A1": ("l1-context32", 0.40, "l1"),
    "A2": ("half-mse-context16", 0.20, "half_mse"),
}


def configuration(arm, config_dir, overrides=()):
    name, context, objective = ARMS[arm]
    fixed = [
        "model=vit_s",
        "slurm=h200_4gpu",
        "seed=20260729",
        f"run.name={arm}-{name}",
        "logging.wandb=false",
        "probe.enabled=false",
        f"mask.context_ratio={context}",
        "mask.context_dropout=0.2",
        "mask.mode_shares=[0.45,0.35,0.20,0.0]",
        "optim.main_epochs=10",
        "optim.cooldown_epochs=2",
        "optim.ema_start=0.996",
        "optim.ema_end=1.0",
        "checkpoint.requeue=false",
        "checkpoint.keep_last=2",
        "checkpoint.keep_best=false",
        "checkpoint.steps=1000",
        "checkpoint.early_steps=[]",
        "checkpoint.milestone_fractions=[0.5,1.0]",
        "runtime.allow_world_size_change=false",
        "logging.monitor_every_steps=100",
        "profiling.enabled=true",
        "profiling.detailed_timing=false",
        "profiling.data_path=configuration-shared-hr24",
        "monitor.alarm_action=warn",
        "monitor.grace_steps=2048",
        "distributed.overlap_gradient_reduction=true",
    ]
    # Only deployment paths may vary; scientific settings above remain fixed.
    if any(not x.startswith(("paths.", "site.")) for x in overrides):
        raise ValueError(
            "Only paths.* or site.* overrides are supported by this fixed recipe"
        )
    with initialize_config_dir(
        config_dir=str(config_dir.resolve()), version_base="1.3"
    ):
        config = OmegaConf.to_container(
            compose(config_name="pretrain", overrides=fixed + list(overrides)),
            resolve=True,
        )
    config["optim"]["c4_loss"] = objective
    config["optim"]["c4_loss_precision"] = (
        "production native for L1; FP32 residual square for half-MSE; FP32 diagnostics for both"
    )
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    args, overrides = parser.parse_known_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        raise ValueError("The reported configuration checks use four GPUs per model")
    config = configuration(args.arm, args.config_dir, overrides)
    from ctjepa.training import pretrain

    original_model, original_logger = pretrain.CTJEPA, pretrain.RunLogger
    loss = AblationLoss(
        beta=config["optim"]["foreground_beta"], objective=config["optim"]["c4_loss"]
    )
    pretrain.ForegroundJEPALoss = lambda beta: loss

    def model_factory(*a, **kw):
        model = original_model(*a, **kw)
        if int(os.environ.get("RANK", "0")) == 0:
            h = hashlib.sha256()
            for key, value in model.state_dict().items():
                h.update(key.encode())
                h.update(str(tuple(value.shape)).encode())
                h.update(value.detach().cpu().numpy().tobytes())
            path = Path(config["paths"]["checkpoints"]) / "initial-state.json"
            value = {"sha256": h.hexdigest(), "seed": 20260729, "variant": "vit_s"}
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                assert json.loads(path.read_text()) == value
            else:
                with path.open("x") as f:
                    json.dump(value, f, indent=2)
        return model

    class Logger(original_logger):
        def log(self, values, *, step=None):
            if "train/loss" in values:
                values = {
                    **values,
                    **{k: float(v.cpu()) for k, v in loss.diagnostics.items()},
                }
            super().log(values, step=step)

    pretrain.CTJEPA, pretrain.RunLogger = model_factory, Logger
    try:
        pretrain.train(config)
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
