import numpy as np
from vslam.geometry import rodrigues_to_R

from objmatch.register import apply, register


def room_cloud(n=20000, seed=0):
    """Points on the inside of a box plus a few 'furniture' boxes: enough geometric structure for FPFH."""
    rng = np.random.default_rng(seed)
    pts = []
    half = np.array([3.0, 1.5, 2.5])
    for axis in range(3):
        for sign in (-1, 1):
            P = rng.uniform(-half, half, (n // 8, 3))
            P[:, axis] = sign * half[axis]
            pts.append(P)
    furniture = (([1.0, 1.2, 0.5], [0.6, 0.3, 0.4]), ([-1.5, 1.0, -1.0], [0.3, 0.5, 0.3]),
                 ([0.0, 1.3, 1.5], [0.8, 0.2, 0.3]))
    for c, e in furniture:
        P = rng.uniform(-1, 1, (n // 12, 3))
        k = rng.integers(0, 3, len(P))
        P[np.arange(len(P)), k] = np.sign(P[np.arange(len(P)), k])
        pts.append(np.array(c) + P * np.array(e))
    return np.vstack(pts)


def test_recovers_similarity_with_noise_and_partial_overlap():
    rng = np.random.default_rng(1)
    target = room_cloud()
    R = rodrigues_to_R(np.array([0.3, -1.1, 0.4]))
    s, t = 0.37, np.array([2.0, -0.5, 4.0])  # monocular reconstructions disagree in scale too
    source = room_cloud(seed=2)
    source = source[source[:, 0] < 1.8]  # the second scan saw only part of the room
    source = (source - t) @ R / s  # inverse of target = s R source + t
    source += rng.normal(0, 0.01 / s, source.shape)
    res = register(source, target, voxel=0.05)
    assert abs(res.scale - s) / s < 0.02, res.scale
    est = apply(res.transform, source)
    truth = s * source @ R.T + t
    assert np.median(np.linalg.norm(est - truth, axis=1)) < 0.03
    assert res.fitness > 0.5
