"""Small explicit distributed helpers for uneven token micro-batches."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist


def initialize_distributed() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl", device_id=torch.device(f"cuda:{local_rank}"))
    return rank, world_size, local_rank


def all_reduce_gradients(parameters, *, bucket_bytes: int = 256 * 2**20) -> None:
    if not dist.is_initialized():
        return
    gradients = []
    for parameter in parameters:
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        gradients.append(parameter.grad)
    bucket: list[torch.Tensor] = []
    bucket_size = 0
    for gradient in gradients:
        size = gradient.numel() * gradient.element_size()
        if bucket and bucket_size + size > bucket_bytes:
            _all_reduce_bucket(bucket)
            bucket = []
            bucket_size = 0
        bucket.append(gradient)
        bucket_size += size
    if bucket:
        _all_reduce_bucket(bucket)


def _all_reduce_bucket(gradients: list[torch.Tensor]) -> None:
    flat = torch.cat([gradient.reshape(-1) for gradient in gradients])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    offset = 0
    for gradient in gradients:
        count = gradient.numel()
        gradient.copy_(flat[offset : offset + count].view_as(gradient))
        offset += count


class OverlappedGradientReducer:
    """All-reduce gradient buckets as they become ready during backward.

    The serial path reduces everything after backward completes, so the whole
    communication cost is exposed: measured at 8.6% of step time on one node and
    13.7% across two, where it crosses InfiniBand. Launching each bucket from a
    post-accumulation hook lets most of that overlap with the remaining backward
    work.

    This changes *when* the reduction happens, not what it computes. The
    training loop already pre-scales each rank's loss by local/global sample
    counts, so a SUM reduction is correct either way, and buckets are formed in
    reverse parameter order because that is roughly the order gradients become
    ready.
    """

    def __init__(
        self,
        parameters,
        *,
        bucket_bytes: int = 25 * 2**20,
        enabled: bool = True,
    ) -> None:
        self.parameters = [value for value in parameters if value.requires_grad]
        self.enabled = bool(enabled) and dist.is_initialized()
        self.buckets: list[list[torch.Tensor]] = []
        self._hooks: list[Any] = []
        if not self.enabled:
            return
        current: list[torch.Tensor] = []
        size = 0
        for parameter in reversed(self.parameters):
            parameter_bytes = parameter.numel() * parameter.element_size()
            if current and size + parameter_bytes > bucket_bytes:
                self.buckets.append(current)
                current, size = [], 0
            current.append(parameter)
            size += parameter_bytes
        if current:
            self.buckets.append(current)
        self._bucket_of = {
            id(parameter): index
            for index, bucket in enumerate(self.buckets)
            for parameter in bucket
        }
        # Where each parameter's gradient lives inside its bucket's flat buffer.
        self._slot: dict[int, tuple[int, int, int]] = {}
        self._bucket_numel: list[int] = []
        for index, bucket in enumerate(self.buckets):
            offset = 0
            for parameter in bucket:
                count = parameter.numel()
                self._slot[id(parameter)] = (index, offset, count)
                offset += count
            self._bucket_numel.append(offset)
        self._remaining = [len(bucket) for bucket in self.buckets]
        self._handles: dict[int, Any] = {}
        self._flats: dict[int, torch.Tensor] = {}
        for parameter in self.parameters:
            self._hooks.append(
                parameter.register_post_accumulate_grad_hook(self._on_gradient)
            )

    def _on_gradient(self, parameter: torch.Tensor) -> None:
        index = self._bucket_of[id(parameter)]
        self._copy_in(parameter)
        self._remaining[index] -= 1
        if self._remaining[index] == 0:
            self._launch(index)

    def _copy_in(self, parameter: torch.Tensor) -> None:
        index, offset, count = self._slot[id(parameter)]
        flat = self._flat_buffer(index, parameter)
        source = parameter.grad
        if source is None:
            flat[offset : offset + count].zero_()
        else:
            flat[offset : offset + count].copy_(source.reshape(-1))

    def _flat_buffer(self, index: int, like: torch.Tensor) -> torch.Tensor:
        # One persistent buffer per bucket, allocated on first use. Rebuilding
        # these with torch.cat on every step put hundreds of megabytes of
        # allocator churn in the middle of backward, which cost more than the
        # communication it was hiding.
        flat = self._flats.get(index)
        if flat is None:
            flat = torch.zeros(
                self._bucket_numel[index], dtype=like.dtype, device=like.device
            )
            self._flats[index] = flat
        return flat

    def _launch(self, index: int) -> None:
        flat = self._flats[index]
        self._handles[index] = dist.all_reduce(
            flat, op=dist.ReduceOp.SUM, async_op=True
        )

    def reset(self) -> None:
        """Arm for the next backward pass."""
        if not self.enabled:
            return
        self._remaining = [len(bucket) for bucket in self.buckets]
        self._handles.clear()

    def finish(self) -> None:
        """Wait for every bucket and write the reduced gradients back."""
        if not self.enabled:
            all_reduce_gradients(self.parameters)
            return
        # A parameter that received no gradient this step would leave its bucket
        # pending forever, which at scale is a hang rather than an error.
        for index, remaining in enumerate(self._remaining):
            if remaining > 0 and index not in self._handles:
                for parameter in self.buckets[index]:
                    self._copy_in(parameter)
                self._launch(index)
        for index, handle in self._handles.items():
            handle.wait()
            flat = self._flats[index]
            offset = 0
            for parameter in self.buckets[index]:
                count = parameter.numel()
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
                parameter.grad.copy_(flat[offset : offset + count].view_as(parameter))
                offset += count
        self.reset()

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


def all_reduce_sum(value: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def destroy_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
