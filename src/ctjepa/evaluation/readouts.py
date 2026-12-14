"""Class-specific attentive MIL readout for manuscript localization."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

READOUTS = ("attentive",)

TOKEN_READOUTS = ("attentive",)


class ReadoutConfig:
    #: attentive head
    epochs: int = 30
    patience: int = 5
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    batch_units: int = 16
    seed: int = 20260803

    def describe(self, readout: str) -> str:
        return (
            "class-specific token attention (classify-then-aggregate), AdamW "
            f"lr={self.learning_rate}, early stopping patience {self.patience}"
        )


def _sample_rows(units: Sequence[Any]) -> tuple[list[str], np.ndarray]:
    """Flatten units into scans, with the index of the unit each scan belongs to."""
    sample_ids, owner = [], []
    for index, unit in enumerate(units):
        for sample_id in unit.sample_ids:
            sample_ids.append(sample_id)
            owner.append(index)
    return sample_ids, np.asarray(owner, dtype=np.int64)


def _attentive(
    pack,
    fit_units: Sequence[Any],
    fit_labels: np.ndarray,
    validation_units: Sequence[Any],
    validation_labels: np.ndarray,
    score_units: Sequence[Any],
    config: ReadoutConfig,
    fitted_state: dict[str, Any] | None = None,
) -> np.ndarray:
    import torch

    from ctjepa.evaluation.probes import (
        ClassifyThenAggregateMIL,
        masked_weighted_bce,
        positive_weights,
    )

    fitted_state = {} if fitted_state is None else fitted_state
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    width = pack.width
    classes = fit_labels.shape[1]
    torch.manual_seed(config.seed)
    model = ClassifyThenAggregateMIL(width, classes).to(device)
    weights = torch.from_numpy(positive_weights(fit_labels)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    def batches(units, labels, shuffle, seed):
        order = np.argsort([pack.length(u.sample_ids[0]) for u in units])
        blocks = [
            order[i : i + config.batch_units]
            for i in range(0, len(order), config.batch_units)
        ]
        if shuffle:
            np.random.default_rng(seed).shuffle(blocks)
        for block in blocks:
            chosen = [units[i] for i in block]
            yield chosen, torch.from_numpy(labels[block]).to(device)

    def forward(chosen):
        sample_ids, owner = _sample_rows(chosen)
        lengths = [pack.length(s) for s in sample_ids]
        longest = max(lengths)
        values = torch.zeros(
            (len(sample_ids), longest, width), dtype=torch.float32, device=device
        )
        valid = torch.zeros((len(sample_ids), longest), dtype=torch.bool, device=device)
        for i, (sample_id, length) in enumerate(zip(sample_ids, lengths)):
            tokens = np.asarray(pack.tokens(sample_id), dtype=np.float32)
            values[i, :length] = torch.from_numpy(tokens).to(device)
            valid[i, :length] = True
        logits, _, _ = model(values, valid)
        owner_t = torch.from_numpy(owner).to(device)
        pooled = torch.zeros(
            (len(chosen), logits.shape[1]), dtype=logits.dtype, device=device
        )
        pooled.index_add_(0, owner_t, logits)
        counts = torch.bincount(owner_t, minlength=len(chosen)).to(logits.dtype)
        return pooled / counts.clamp_min(1)[:, None]

    best_state, best_loss, stale = None, float("inf"), 0
    for epoch in range(1, config.epochs + 1):
        model.train()
        for chosen, targets in batches(
            fit_units, fit_labels, True, config.seed + epoch
        ):
            if not bool(torch.isfinite(targets).any()):
                continue
            loss = masked_weighted_bce(forward(chosen), targets, weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        total, seen = 0.0, 0
        with torch.no_grad():
            for chosen, targets in batches(
                validation_units, validation_labels, False, 0
            ):
                known = int(torch.isfinite(targets).sum())
                if not known:
                    continue
                total += (
                    float(masked_weighted_bce(forward(chosen), targets, weights))
                    * known
                )
                seen += known
        current = total / max(seen, 1)
        if current < best_loss - 1e-4:
            best_loss, stale = current, 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            stale += 1
        if stale >= config.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    scores = np.zeros((len(score_units), classes), dtype=np.float64)
    index = 0
    with torch.no_grad():
        for start in range(0, len(score_units), config.batch_units):
            chosen = list(score_units[start : start + config.batch_units])
            scores[index : index + len(chosen)] = forward(chosen).float().cpu().numpy()
            index += len(chosen)
    # The head is a few hours of fitting and the only thing that can reproduce
    # this run's per-token attention, so it is handed back rather than dropped.
    fitted_state["state_dict"] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    fitted_state["width"] = width
    fitted_state["classes"] = classes
    fitted_state["learning_rate"] = config.learning_rate
    fitted_state["best_validation_loss"] = best_loss
    return scores


def run_readout(
    readout: str,
    pack,
    fit_units: Sequence[Any],
    fit_labels: np.ndarray,
    score_units: Sequence[Any],
    config: ReadoutConfig,
    *,
    validation_units: Sequence[Any] | None = None,
    validation_labels: np.ndarray | None = None,
    fitted_state: dict[str, Any] | None = None,
) -> np.ndarray:
    """Unit-level scores for `score_units`, fitted on `fit_units`.

    `fitted_state`, when given, receives the trained token head so it can be
    saved for attention, localization and token deletion.
    """
    if readout not in READOUTS:
        raise ValueError(f"readout must be one of {READOUTS}")
    if readout == "attentive":
        if validation_units is None or validation_labels is None:
            raise ValueError("the attentive head needs a validation split")
        return _attentive(
            pack,
            fit_units,
            fit_labels,
            validation_units,
            validation_labels,
            score_units,
            config,
            fitted_state,
        )
