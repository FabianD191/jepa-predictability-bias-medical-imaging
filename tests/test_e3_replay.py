import numpy as np
import torch
from ctjepa.evaluation.e3_replay import (
    exposure_state,
    region_token_distances_mm,
    token_counts,
)


def test_token_counts_and_voxel_mass_states():
    regions = torch.zeros((1, 8, 8, 16), dtype=torch.bool)
    regions[0, :4, :4, :4] = True
    counts = token_counts(regions, patch_size_zyx=(8, 8, 8))
    assert counts.tolist() == [[64, 0]]
    assert (
        exposure_state(counts[0], torch.tensor([0]), torch.tensor([1]))[0]
        == "fully_visible"
    )
    assert (
        exposure_state(counts[0], torch.tensor([1]), torch.tensor([0]))[0]
        == "fully_hidden_targeted"
    )


def test_token_counts_accepts_zero_regions():
    counts = token_counts(
        torch.zeros((0, 8, 8, 16), dtype=torch.bool),
        patch_size_zyx=(8, 8, 8),
    )
    assert counts.shape == (0, 2)


def test_boundary_to_token_box_distance_is_physical():
    regions = torch.zeros((1, 8, 8, 24), dtype=torch.bool)
    regions[0, 2:6, 2:6, 2:6] = True
    distances = region_token_distances_mm(
        regions,
        torch.tensor([0, 1, 2]),
        patch_size_zyx=(8, 8, 8),
        spacing_zyx=(1.0, 1.0, 1.0),
    )
    assert distances[0, 0] == 0.0
    assert np.isclose(distances[0, 1], 2.5)
    assert np.isclose(distances[0, 2], 10.5)


def test_neighbour_search_matches_brute_boundary_to_box_distance():
    from scipy import ndimage

    region = torch.zeros((1, 24, 24, 24), dtype=torch.bool)
    region[0, 3:19, 5:18, 2:21] = True
    region[0, 10:15, 9:14, 8:16] = False
    kept = torch.arange(27)
    actual = region_token_distances_mm(
        region,
        kept,
        patch_size_zyx=(8, 8, 8),
        spacing_zyx=(1.5, 1.0, 1.0),
    )[0]
    mask = region[0].numpy()
    boundary = mask & ~ndimage.binary_erosion(
        mask, structure=np.ones((3, 3, 3), dtype=bool), border_value=0
    )
    points = (np.argwhere(boundary) + 0.5) * np.asarray((1.5, 1.0, 1.0))
    patch_mm = np.asarray((12.0, 8.0, 8.0))
    expected = []
    for flat in range(27):
        grid = np.asarray(np.unravel_index(flat, (3, 3, 3)))
        low = grid * patch_mm
        high = low + patch_mm
        delta = np.maximum(np.maximum(low - points, points - high), 0.0)
        expected.append(np.sqrt(np.square(delta).sum(axis=1)).min())
    assert np.allclose(actual, expected)
