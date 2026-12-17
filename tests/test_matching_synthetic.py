"""End to end on a ray-traced room with exact ground truth: build a model from one camera
path, find it from a *different* camera path, and check the recovered poses."""
import numpy as np
import pytest
from vslam import VisualSLAM
from vslam.geometry import camera_center, invert_T, make_T, rodrigues_to_R, umeyama
from vslam.synthetic import BoxRoom, default_camera, orbit_trajectory

from objmatch import ObjectMatcher, ObjectModel, build_model


def query_path(n=60):
    """A different path: closer to the far wall, other heights and headings."""
    poses = []
    for i in range(n):
        a = 2 * np.pi * i / n
        C = np.array([0.5 * np.sin(a), 0.3 * np.cos(a), -0.4 + 0.3 * np.cos(a)])
        R_wc = rodrigues_to_R(np.array([0.08 * np.sin(a), -0.25 * np.cos(a), 0.05]))
        poses.append(make_T(R_wc.T, -R_wc.T @ C))
    return poses


@pytest.fixture(scope="module")
def setup():
    cam, room = default_camera(), BoxRoom(seed=3)
    ref_poses = orbit_trajectory(150, radius=0.6)
    slam = VisualSLAM(cam)
    for i, T in enumerate(ref_poses):
        slam.process(room.render(cam, T)[0], i / 30)
    slam.global_bundle_adjustment()
    model = build_model(slam)
    kfs = list(slam.keyframes.values())
    src = np.array([camera_center(k.T_cw) for k in kfs])
    dst = np.array([camera_center(ref_poses[k.id]) for k in kfs])
    sim3 = umeyama(src, dst, with_scale=True)
    return cam, room, model, sim3


def errors(results, poses, sim3):
    s, R, t = sim3
    pos, rot = [], []
    for r, T_gt in zip(results, poses):
        if not r.found:
            continue
        T_oc = invert_T(r.T_co)
        c = s * R @ T_oc[:3, 3] + t
        pos.append(np.linalg.norm(c - camera_center(T_gt)))
        dR = (R @ T_oc[:3, :3]).T @ invert_T(T_gt)[:3, :3]
        rot.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
    return np.array(pos), np.array(rot)


@pytest.mark.parametrize("tracking", [True, False], ids=["track", "detect-every-frame"])
def test_finds_the_model_from_a_new_path(setup, tracking):
    cam, room, model, sim3 = setup
    poses = query_path()
    m = ObjectMatcher(model, cam, tracking=tracking)
    results = [m.process(room.render(cam, T)[0], i / 30) for i, T in enumerate(poses)]
    found = np.mean([r.found for r in results])
    pos, rot = errors(results, poses, sim3)
    assert found > 0.9, found
    assert np.median(pos) < 0.05, np.median(pos)  # 5 cm in a 8 m x 5 m x 8 m room
    assert np.median(rot) < 1.0, np.median(rot)
    if tracking:
        assert sum(r.mode == "track" for r in results) > 0.8 * len(results)


def test_does_not_hallucinate_in_another_room(setup):
    cam, _, model, _ = setup
    other = BoxRoom(seed=99)  # different textures everywhere
    m = ObjectMatcher(model, cam)
    results = [m.process(other.render(cam, T)[0], i / 30) for i, T in enumerate(query_path(20))]
    assert sum(r.found for r in results) == 0


def test_model_roundtrip_and_box(setup, tmp_path):
    _, _, model, _ = setup
    p = tmp_path / "m.npz"
    model.save(str(p))
    m2 = ObjectModel.load(str(p))
    np.testing.assert_array_equal(m2.descriptors, model.descriptors)
    np.testing.assert_allclose(m2.points, model.points)
    corners, axes = model.bounding_box()
    assert corners.shape == (8, 3)
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-9)
    assert len(model.descriptors) > len(model)  # several viewpoints per point
