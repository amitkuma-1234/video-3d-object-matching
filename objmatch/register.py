"""3D-3D matching: register two point clouds / reconstructions of the same object or scene.

Monocular reconstructions have an arbitrary scale each, so the transform is a similarity
(rotation, translation **and scale**):
  1. normalise both clouds to unit size (median distance to the centroid), voxel down-sample
  2. FPFH descriptors (Rusu et al. 2009) -> feature matches
  3. RANSAC over matches with a similarity estimator (Umeyama), edge-length and distance checks
  4. ICP refinement (point-to-point with scale)
FPFH is not scale invariant and the normalisation is only right when both clouds cover the
same part of the scene. With partial overlap the two "unit sizes" differ, so steps 2-4 are run
for a few relative scale hypotheses and the alignment with the best fitness wins.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d


@dataclass
class RegistrationResult:
    transform: np.ndarray  # 4x4 similarity mapping source -> target (scale in the 3x3 block)
    scale: float
    fitness: float  # fraction of source points with a target neighbour after alignment
    inlier_rmse: float  # in target units
    n_correspondences: int


def _normalise(P: np.ndarray):
    c = np.median(P, 0)
    s = float(np.median(np.linalg.norm(P - c, axis=1))) or 1.0
    N = np.eye(4)
    N[:3, :3] /= s
    N[:3, 3] = -c / s
    return N, s


def _cloud(P: np.ndarray, voxel: float):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc = pc.voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30))
    f = o3d.pipelines.registration.compute_fpfh_feature(
        pc, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 6, max_nn=100))
    return pc, f


def register(source: np.ndarray, target: np.ndarray, voxel: float = 0.05, max_iter: int = 100_000,
             icp: bool = True, scales=(0.7, 0.8, 0.9, 1.0, 1.12, 1.25, 1.4), seed: int = 0) -> RegistrationResult:
    """Similarity transform taking `source` points onto `target` points (both (N, 3))."""
    Ns, _ = _normalise(np.asarray(source, float))
    Nt, s_t = _normalise(np.asarray(target, float))
    src = np.asarray(source) @ Ns[:3, :3].T + Ns[:3, 3]
    tgt = np.asarray(target) @ Nt[:3, :3].T + Nt[:3, 3]
    pt, ft = _cloud(tgt, voxel)
    reg = o3d.pipelines.registration
    est = reg.TransformationEstimationPointToPoint(with_scaling=True)
    checks = [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(voxel * 2)]
    best = None
    for k in scales:
        o3d.utility.random.seed(seed)
        ps, fs = _cloud(src * k, voxel)
        r = reg.registration_ransac_based_on_feature_matching(
            ps, pt, fs, ft, True, voxel * 2, est, 4, checks, reg.RANSACConvergenceCriteria(max_iter, 0.999))
        T = r.transformation
        if icp:
            r = reg.registration_icp(ps, pt, voxel * 1.5, T, est, reg.ICPConvergenceCriteria(max_iteration=60))
            T = r.transformation
        # score every hypothesis the same way: fitness at a fixed distance in target units
        ev = reg.evaluate_registration(ps, pt, voxel * 1.5, T)
        if best is None or ev.fitness > best[1].fitness + 1e-9:
            K = np.diag([k, k, k, 1.0])
            best = (T @ K, ev)
    T, ev = best
    M = np.linalg.inv(Nt) @ T @ Ns  # back to the original units: target^-1 . T . source
    scale = float(np.cbrt(np.linalg.det(M[:3, :3])))
    return RegistrationResult(M, scale, float(ev.fitness), float(ev.inlier_rmse) * s_t, len(ev.correspondence_set))


def apply(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    return np.asarray(P) @ T[:3, :3].T + T[:3, 3]
