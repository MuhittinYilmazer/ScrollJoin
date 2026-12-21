"""Run in a built Villa spiral-fitting environment. No checkpoint or CT data."""
import numpy as np
from vc_spiral.spiral_sampling import PatchSatisfactionAtlas


def targets(shape):
    rows, cols = shape
    atlas = PatchSatisfactionAtlas(
        [np.ones(shape, dtype=bool)],
        [np.zeros((rows + 1, cols + 1), dtype=np.float32)], -1., 1.)
    theta = np.array([.1, .1, .2], dtype=np.float32)
    shifted = np.array([30., 30., 40.], dtype=np.float32)
    return atlas.unwrap_targets(theta, shifted, 10.)["target_winding_indices"].tolist()


if __name__ == "__main__":
    for shape in [(1, 3), (3, 1)]:
        print(shape, targets(shape))
