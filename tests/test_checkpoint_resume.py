import copy

import torch
from ctjepa.masks import MaskSampler
from ctjepa.training.checkpoint import CheckpointManager, TrainPosition
from ctjepa.training.monitors import CollapseMonitor
from ctjepa.training.pretrain import _uniform_sample_mean_loss
from ctjepa.training.schedules import MaskSchedule, ScheduleConfig, TrainingSchedules
from torch import nn


def test_training_schedules_resume_exactly() -> None:
    config = ScheduleConfig(main_presentations=100, cooldown_presentations=20)
    schedules = TrainingSchedules(config)
    batch_sizes = [2, 3, 11, 7, 17, 20, 20, 20, 7]
    values = []
    for batch_size in batch_sizes:
        values.append(schedules.values(batch_size))
        schedules.advance(batch_size)
    state = schedules.state_dict()
    resumed = TrainingSchedules(config)
    resumed.load_state_dict(state)
    assert resumed.presentations == sum(batch_sizes)
    assert resumed.values() == schedules.values()
    assert values[0]["learning_rate"] < config.peak_lr
    assert values[1]["learning_rate"] == config.peak_lr
    # The default horizon runs the cosine across main+cooldown, so the cooldown
    # is still learning rather than sitting at minimum_lr.
    assert config.lr_decay_horizon == "total"
    assert values[-1]["learning_rate"] > config.minimum_lr
    assert values[-1]["learning_rate"] < config.peak_lr
    assert values[-1]["weight_decay"] == config.weight_decay_end
    assert values[-1]["presentations_consumed"] == sum(batch_sizes)


def test_unequal_rank_batches_have_uniform_global_sample_weight() -> None:
    rank_zero = _uniform_sample_mean_loss(
        torch.tensor(1.0), local_samples=1, global_samples=3
    )
    rank_one = _uniform_sample_mean_loss(
        torch.tensor(4.0), local_samples=2, global_samples=3
    )
    torch.testing.assert_close(rank_zero + rank_one, torch.tensor(3.0))
    expected = torch.tensor([1.0, 3.0, 5.0]).mean()
    torch.testing.assert_close(rank_zero + rank_one, expected)


class DummyJEPA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.student = nn.Linear(4, 4)
        self.teacher = copy.deepcopy(self.student).requires_grad_(False)
        self.teacher_output_norm = nn.LayerNorm(4)
        self.predictor = nn.Linear(4, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.predictor(self.student(values)).square().mean()


def run_steps(model, optimizer, count: int) -> list[float]:
    losses = []
    for _ in range(count):
        optimizer.zero_grad(set_to_none=True)
        loss = model(torch.randn(3, 4))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def test_full_checkpoint_restores_bit_comparable_loss(tmp_path) -> None:
    torch.manual_seed(123)
    model = DummyJEPA()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    config = ScheduleConfig(main_presentations=10, cooldown_presentations=2)
    schedules = TrainingSchedules(config)
    mask_schedule = MaskSchedule()
    mask_sampler = MaskSampler(seed=17)
    monitor = CollapseMonitor()
    position = TrainPosition(epoch=2, schedule_offset=32, global_step=3)
    schedules.advance(7)
    mask_schedule.advance(7)
    run_steps(model, optimizer, 3)
    manager = CheckpointManager(tmp_path)
    checkpoint = manager.save(
        model=model,
        optimizer=optimizer,
        schedules=schedules,
        mask_schedule=mask_schedule,
        mask_sampler=mask_sampler,
        monitor=monitor,
        position=position,
        worker_rng_states={0: torch.Generator().manual_seed(9).get_state()},
        training_loss=0.5,
        resolved_config={"test": True},
    )
    expected_losses = run_steps(model, optimizer, 3)

    restored_model = DummyJEPA()
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
    restored_schedules = TrainingSchedules(config)
    restored_mask_schedule = MaskSchedule()
    restored_mask_sampler = MaskSampler(seed=999)
    restored_monitor = CollapseMonitor()
    restored_position, worker_states, resolved = manager.load(
        checkpoint,
        model=restored_model,
        optimizer=restored_optimizer,
        schedules=restored_schedules,
        mask_schedule=restored_mask_schedule,
        mask_sampler=restored_mask_sampler,
        monitor=restored_monitor,
    )
    actual_losses = run_steps(restored_model, restored_optimizer, 3)
    assert actual_losses == expected_losses
    assert restored_position.epoch == 2
    assert restored_position.schedule_offset == 32
    assert restored_schedules.presentations == 7
    assert restored_mask_schedule.presentations == 7
    assert 0 in worker_states
    assert resolved == {"test": True}
