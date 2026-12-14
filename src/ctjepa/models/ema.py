"""EMA teacher helpers."""

from __future__ import annotations

import copy

import torch
from torch import nn


def make_ema_teacher(student: nn.Module) -> nn.Module:
    teacher = copy.deepcopy(student)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


@torch.no_grad()
def update_ema_teacher(student: nn.Module, teacher: nn.Module, momentum: float) -> None:
    if not 0 <= momentum <= 1:
        raise ValueError("EMA momentum must be in [0, 1]")
    student_parameters = dict(student.named_parameters())
    teacher_parameters = dict(teacher.named_parameters())
    if student_parameters.keys() != teacher_parameters.keys():
        raise ValueError("student and teacher parameter structures differ")
    for name, teacher_value in teacher_parameters.items():
        teacher_value.lerp_(student_parameters[name].detach(), 1.0 - momentum)
    student_buffers = dict(student.named_buffers())
    teacher_buffers = dict(teacher.named_buffers())
    for name, teacher_value in teacher_buffers.items():
        teacher_value.copy_(student_buffers[name])
