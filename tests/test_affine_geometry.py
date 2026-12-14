import math

import torch
from ctjepa.data.affine import affine_theta_zyx


def test_correct_affine_rotates_only_in_axial_xy_plane() -> None:
    theta = affine_theta_zyx(
        (20, 40, 80),
        angle_radians=torch.tensor(math.pi / 2),
        scale=torch.tensor(1.0),
        translation_zyx=torch.zeros(3),
        convention="xyz_correct",
    )[0]
    torch.testing.assert_close(theta[2, :3], torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(
        theta[:2, :2], torch.tensor([[0.0, -1.0], [1.0, 0.0]]), atol=1e-6, rtol=0
    )


def test_correct_affine_maps_zyx_voxel_translation_to_xyz() -> None:
    theta = affine_theta_zyx(
        (20, 40, 80),
        angle_radians=torch.tensor(0.0),
        scale=torch.tensor(1.0),
        translation_zyx=torch.tensor([2.0, 4.0, 8.0]),
        convention="xyz_correct",
    )[0]
    # XYZ translation / XYZ shape = [8/80, 4/40, 2/20].
    torch.testing.assert_close(theta[:, 3], torch.tensor([0.2, 0.2, 0.2]))
