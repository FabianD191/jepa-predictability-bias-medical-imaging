"""Body-restricted block mask sampler.

The two production modes reproduce Vol-JEPA (NeuroVFM, Nature Medicine 2026,
Extended Data Fig. 3a): "(1) multiple large crops are sampled, with their union
forming the masked target, and (2) a small crop is sampled as context, with the
complement being the target. A random subset of context patches is then dropped,
serving as additional target patches to predict." The context ratio (0.20 for CT)
and patch dropout (0.20) are that paper's tuned CT values.

``multi_scale_blocks`` reproduces Neuro-JEPA (arXiv 2606.14957), which samples
blocks iteratively "with a spatial scale drawn from one of three ranges,
[0.0,0.2], [0.2,0.5], or [0.5,0.7], and a depth scale drawn from the range of
[0.0,1.0]" until the masking ratio is reached.

Both papers size blocks *relative to the volume* and sample *until the ratio is
met*. Block sizes are therefore fractions of the current volume's token-grid
extent, which also makes every mode invariant to patient size and to the
configured token size.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

MASK_MODES = (
    "multi_block_target",
    "single_crop_context",
    "multi_scale_blocks",
    "cross_slab",
)


@dataclass(frozen=True)
class MaskSamplerConfig:
    context_ratio: float = 0.20
    context_dropout: float = 0.20
    # Keep the fourth zero-probability slot to preserve the exact RNG draws.
    mode_shares: tuple[float, float, float, float] = (0.45, 0.35, 0.20, 0.0)
    # Vol-JEPA "large crops": per-axis extent fractions, drawn independently so
    # blocks are anisotropic. The union is sampled until the target ratio is met,
    # which yields the paper's "one or more large blocks" naturally.
    large_block_scale: tuple[float, float] = (0.45, 0.90)
    # Neuro-JEPA multiscale: an in-plane bucket is drawn per block, with the
    # depth extent drawn independently over the full range.
    multiscale_inplane_buckets: tuple[tuple[float, float], ...] = field(
        default=((0.0, 0.2), (0.2, 0.5), (0.5, 0.7))
    )
    multiscale_depth_scale: tuple[float, float] = (0.0, 1.0)
    # Safety bound on the sampling loop; reaching it is reported by the sampler.
    maximum_blocks: int = 256
    cross_slab_gap_patches: int = 2  # retained checkpoint-schema field; unused

    def validate(self) -> None:
        if not 0 < self.context_ratio < 1:
            raise ValueError("context ratio must be in (0, 1)")
        if not 0 <= self.context_dropout < 1:
            raise ValueError("context dropout must be in [0, 1)")
        if len(self.mode_shares) != len(MASK_MODES):
            raise ValueError("one share is required per mask mode")
        if any(share < 0 for share in self.mode_shares):
            raise ValueError("mask mode shares must be non-negative")
        if abs(sum(self.mode_shares) - 1.0) > 1e-8:
            raise ValueError("mask mode shares must sum to one")
        for name, bounds in (
            ("large_block_scale", self.large_block_scale),
            ("multiscale_depth_scale", self.multiscale_depth_scale),
        ):
            if len(bounds) != 2 or not 0.0 <= bounds[0] <= bounds[1] <= 1.0:
                raise ValueError(f"{name} must be an ordered fraction pair in [0, 1]")
        if not self.multiscale_inplane_buckets:
            raise ValueError("at least one multiscale bucket is required")
        for bounds in self.multiscale_inplane_buckets:
            if len(bounds) != 2 or not 0.0 <= bounds[0] <= bounds[1] <= 1.0:
                raise ValueError("multiscale buckets must be fraction pairs in [0, 1]")
        if self.maximum_blocks < 1:
            raise ValueError("maximum_blocks must be positive")
        if self.mode_shares[-1] != 0:
            raise ValueError("The reserved fourth mode must have zero probability")


@dataclass(frozen=True)
class SampleMask:
    context_indices: torch.Tensor
    target_indices: torch.Tensor
    mode: str


def _random_permutation(
    count: int, generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    return torch.randperm(count, generator=generator, device=device)


def _normalised_grid(coordinates: torch.Tensor) -> torch.Tensor:
    """Remove bbox translation and recover integer patch-grid coordinates."""
    shifted = coordinates.to(torch.float32) - coordinates.amin(dim=0)
    rounded = shifted.round()
    if not torch.allclose(shifted, rounded, atol=1e-4, rtol=0):
        raise ValueError("mask coordinates are not on a unit patch grid")
    return rounded.to(torch.int64)


def _members_of_block(
    grid: torch.Tensor, start: torch.Tensor, size: tuple[int, int, int]
) -> torch.Tensor:
    stop = start + torch.tensor(size, device=grid.device)
    return ((grid >= start) & (grid < stop)).all(dim=1)


def _fill_to_count(
    selected: torch.Tensor,
    desired: int,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    """Trim an overshooting block union, or top up a degenerate undershoot."""
    count = int(selected.sum().item())
    if count > desired:
        ids = torch.nonzero(selected, as_tuple=False).flatten()
        keep = ids[_random_permutation(ids.numel(), generator, ids.device)[:desired]]
        selected = torch.zeros_like(selected)
        selected[keep] = True
    elif count < desired:
        available = torch.nonzero(~selected, as_tuple=False).flatten()
        add = available[
            _random_permutation(available.numel(), generator, available.device)[
                : desired - count
            ]
        ]
        selected = selected.clone()
        selected[add] = True
    return selected


class MaskSampler:
    def __init__(
        self,
        config: MaskSamplerConfig = MaskSamplerConfig(),
        *,
        seed: int = 0,
    ) -> None:
        config.validate()
        self.config = config
        self.generator = torch.Generator().manual_seed(seed)
        self.step = 0
        # Diagnostics: how often the block loop hit its safety cap without
        # reaching the ratio, which is the only path that still random-fills.
        self.block_cap_hits = 0
        self.last_block_count = 0

    def state_dict(self) -> dict[str, object]:
        return {
            "step": self.step,
            "generator_state": self.generator.get_state(),
            "block_cap_hits": self.block_cap_hits,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.step = int(state["step"])
        self.generator.set_state(state["generator_state"])  # type: ignore[arg-type]
        self.block_cap_hits = int(state.get("block_cap_hits", 0))  # type: ignore

    def _uniform(self, low: float, high: float) -> float:
        if high <= low:
            return float(low)
        value = float(torch.rand((), generator=self.generator).item())
        return low + value * (high - low)

    def _draw_mode(self) -> str:
        value = float(torch.rand((), generator=self.generator).item())
        cumulative = 0.0
        for mode, share in zip(MASK_MODES, self.config.mode_shares):
            if share <= 0.0:
                continue
            cumulative += share
            if value < cumulative:
                return mode
        for mode, share in zip(reversed(MASK_MODES), reversed(self.config.mode_shares)):
            if share > 0.0:
                return mode
        raise ValueError("no mask mode has a positive share")

    def _context_count(self, count: int) -> int:
        return min(count - 1, max(1, round(count * self.config.context_ratio)))

    def _single_crop_context(self, grid: torch.Tensor, desired: int) -> torch.Tensor:
        centre_id = int(
            torch.randint(grid.shape[0], (), generator=self.generator).item()
        )
        centre = grid[centre_id]
        distance = (grid - centre).abs().amax(dim=1)
        # Random tie-breaking preserves deterministic geometric locality.
        noise = (
            torch.rand(distance.shape, generator=self.generator, device=grid.device)
            * 1e-3
        )
        ids = torch.argsort(distance.to(torch.float32) + noise)[:desired]
        selected = torch.zeros(grid.shape[0], dtype=torch.bool, device=grid.device)
        selected[ids] = True
        return selected

    def _block_size(
        self, extents: tuple[int, int, int], *, multiscale: bool
    ) -> tuple[int, int, int]:
        """Draw one block size as a fraction of the volume's grid extent."""
        if multiscale:
            bucket_id = int(
                torch.randint(
                    len(self.config.multiscale_inplane_buckets),
                    (),
                    generator=self.generator,
                ).item()
            )
            inplane = self._uniform(*self.config.multiscale_inplane_buckets[bucket_id])
            depth = self._uniform(*self.config.multiscale_depth_scale)
            scales = (depth, inplane, inplane)
        else:
            scales = tuple(
                self._uniform(*self.config.large_block_scale) for _ in range(3)
            )
        return tuple(
            max(1, min(int(extent), int(round(extent * scale))))
            for extent, scale in zip(extents, scales)
        )

    def _block_target(
        self,
        grid: torch.Tensor,
        desired: int,
        *,
        multiscale: bool,
    ) -> torch.Tensor:
        """Union blocks until the target ratio is met, as both papers specify."""
        selected = torch.zeros(grid.shape[0], dtype=torch.bool, device=grid.device)
        extents = tuple(
            int(value) for value in (grid.amax(dim=0) - grid.amin(dim=0) + 1).tolist()
        )
        blocks = 0
        while blocks < self.config.maximum_blocks:
            if int(selected.sum().item()) >= desired:
                break
            size = self._block_size(extents, multiscale=multiscale)
            anchor_id = int(
                torch.randint(grid.shape[0], (), generator=self.generator).item()
            )
            anchor = grid[anchor_id]
            half = torch.tensor(size, device=grid.device) // 2
            selected |= _members_of_block(grid, anchor - half, size)
            blocks += 1
        self.last_block_count = blocks
        if int(selected.sum().item()) < desired:
            self.block_cap_hits += 1
        return _fill_to_count(selected, desired, generator=self.generator)

    def sample_one(
        self,
        grid_coordinates: torch.Tensor,
        *,
        mode: str | None = None,
    ) -> SampleMask:
        if grid_coordinates.ndim != 2 or grid_coordinates.shape[1] != 3:
            raise ValueError("grid coordinates must have shape (tokens, 3)")
        if grid_coordinates.shape[0] < 2:
            raise ValueError("at least two in-body tokens are required")
        output_device = grid_coordinates.device
        # Sampling stays on CPU so the checkpointed generator state is portable
        # across device counts and CUDA versions.
        grid = _normalised_grid(grid_coordinates.detach().cpu())
        mode = self._draw_mode() if mode is None else mode
        if mode not in MASK_MODES[:3]:
            raise ValueError(f"unknown mask mode: {mode}")
        context_count = self._context_count(grid.shape[0])
        if mode == "single_crop_context":
            context = self._single_crop_context(grid, context_count)
            target = ~context
        else:
            target = self._block_target(
                grid,
                grid.shape[0] - context_count,
                multiscale=mode == "multi_scale_blocks",
            )
            context = ~target
        context_ids = torch.nonzero(context, as_tuple=False).flatten()
        # Vol-JEPA: dropped context patches become additional target patches.
        drop_count = min(
            context_ids.numel() - 1,
            max(0, round(context_ids.numel() * self.config.context_dropout)),
        )
        if drop_count:
            order = _random_permutation(
                context_ids.numel(), self.generator, context_ids.device
            )
            dropped = context_ids[order[:drop_count]]
            context[dropped] = False
            target[dropped] = True
        context_ids = torch.nonzero(context, as_tuple=False).flatten()
        target_ids = torch.nonzero(target, as_tuple=False).flatten()
        if not context_ids.numel() or not target_ids.numel():
            raise RuntimeError(f"{mode} produced an empty context or target")
        if torch.isin(context_ids, target_ids).any():
            raise RuntimeError("context and target are not disjoint")
        self.step += 1
        return SampleMask(
            context_ids.to(output_device),
            target_ids.to(output_device),
            mode,
        )

    def sample_batch(
        self,
        coordinates: torch.Tensor,
        slices: list[slice],
    ) -> list[SampleMask]:
        return [self.sample_one(coordinates[sample_slice]) for sample_slice in slices]
