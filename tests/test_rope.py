import math

import pytest
import torch
from ctjepa.models.rope import (
    LONGEST_PERIOD_PATCHES,
    SHORTEST_PERIOD_PATCHES,
    apply_partial_rope_3d,
    frequency_ladder,
    rope_layout,
)


@pytest.mark.parametrize("head_dim", [64])
def test_layout_matches_all_configured_head_dimensions(head_dim: int) -> None:
    assert rope_layout(head_dim) == {
        "head_dim": 64,
        "pairs_per_axis": 10,
        "rotated_dims": 60,
        "unrotated_dims": 4,
    }


def test_frequency_ladders_are_equal_across_axes_and_cover_required_periods() -> None:
    ladders = [frequency_ladder(10) for _ in range(3)]
    assert all(torch.equal(ladders[0], ladder) for ladder in ladders[1:])
    periods = 2 * math.pi / ladders[0]
    assert periods[0].item() == pytest.approx(SHORTEST_PERIOD_PATCHES)
    assert periods[-1].item() == pytest.approx(LONGEST_PERIOD_PATCHES)


def test_attention_logits_depend_only_on_coordinate_difference() -> None:
    generator = torch.Generator().manual_seed(7)
    query = torch.randn(1, 1, 1, 64, generator=generator)
    key = torch.randn(1, 1, 1, 64, generator=generator)
    q_pos = torch.tensor([[[[2.0, 7.0, 11.0]]]])
    k_pos = torch.tensor([[[[5.0, 3.0, 19.0]]]])
    shift = torch.tensor([[[[17.0, -4.0, 2.0]]]])
    first = (
        apply_partial_rope_3d(query, q_pos) * apply_partial_rope_3d(key, k_pos)
    ).sum()
    shifted = (
        apply_partial_rope_3d(query, q_pos + shift)
        * apply_partial_rope_3d(key, k_pos + shift)
    ).sum()
    torch.testing.assert_close(first, shifted, atol=2e-5, rtol=2e-5)


def test_unrotated_content_dimensions_are_unchanged() -> None:
    values = torch.randn(2, 3, 64)
    coordinates = torch.randn(2, 3, 3)
    rotated = apply_partial_rope_3d(values, coordinates)
    torch.testing.assert_close(rotated[..., 60:], values[..., 60:])


def test_coordinates_stay_float32_under_bfloat16_autocast() -> None:
    """bfloat16 coordinates quantise physical positions and break RoPE geometry."""
    from ctjepa.data.gpu_transforms import prepare_volume
    from ctjepa.models.patch_embed import PatchEmbed3D

    image = torch.full((16, 32, 32), -1024.0)
    image[4:12, 8:24, 8:24] = 40.0
    body = torch.zeros((16, 32, 32), dtype=torch.uint8)
    body[4:12, 8:24, 8:24] = 1
    prepared = prepare_volume(image, body, training=False, require_cuda=False)
    embed = PatchEmbed3D(32)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        packed = embed([prepared])
    assert packed.coordinates.dtype == torch.float32
    assert packed.grid_coordinates.dtype == torch.float32
    assert packed.occupancy.dtype == torch.float32


def test_rope_unit_is_explicit_and_physical() -> None:
    """The ladder is stated in coordinate units of ROPE_UNIT_MM, not in tokens."""
    from ctjepa.data.gpu_transforms import ROPE_UNIT_MM
    from ctjepa.models.rope import LONGEST_PERIOD_UNITS, SHORTEST_PERIOD_UNITS

    assert SHORTEST_PERIOD_UNITS * ROPE_UNIT_MM == pytest.approx(48.0)
    assert LONGEST_PERIOD_UNITS * ROPE_UNIT_MM == pytest.approx(960.0)
