"""3D object model: 3D points with the ORB descriptors seen from several viewpoints.

A model is built from a *reference* video with monocular SLAM: every map point that was
observed from at least `min_obs` keyframes becomes a model point, and the descriptors of
its observations (up to `max_desc`, from different keyframes) are kept. Several descriptors
per point make matching robust to viewpoint changes, which matters because the query video
usually looks at the object from other angles than the reference video did.

An optional region of interest (a box drawn on one reference keyframe) restricts the model
to one object instead of the whole scene."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ObjectModel:
    points: np.ndarray  # (N, 3) float64, model frame (= SLAM frame of the reference video)
    descriptors: np.ndarray  # (M, 32) uint8, a few per point from different viewpoints
    desc_point: np.ndarray  # (M,) index into points for every descriptor
    name: str = "object"
    # every observation of every point, grouped by reference keyframe ("views"); used to find
    # which reference views look like a query frame before matching (see ObjectMatcher._detect)
    view_desc: np.ndarray | None = None  # (V, 32) uint8
    view_point: np.ndarray | None = None  # (V,) point index
    view_kf: np.ndarray | None = None  # (V,) keyframe index 0..K-1

    def __post_init__(self):
        self.points = np.asarray(self.points, np.float64)
        self.descriptors = np.asarray(self.descriptors, np.uint8)
        self.desc_point = np.asarray(self.desc_point, np.int64)
        if self.view_desc is None:  # a model without views: one view per descriptor
            self.view_desc, self.view_point = self.descriptors, self.desc_point
            self.view_kf = np.zeros(len(self.descriptors), np.int64)
        self.view_desc = np.asarray(self.view_desc, np.uint8)
        self.view_point = np.asarray(self.view_point, np.int64)
        self.view_kf = np.asarray(self.view_kf, np.int64)

    def __len__(self) -> int:
        return len(self.points)

    @property
    def scale(self) -> float:
        """Robust size of the model (median distance to the centroid)."""
        return float(np.median(np.linalg.norm(self.points - np.median(self.points, 0), axis=1)))

    def bounding_box(self, percentile: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
        """Oriented 3D box (8 corners, 3x3 axes) around the central (100 - 2p) % of the points (PCA)."""
        c = np.median(self.points, 0)
        _, _, Vt = np.linalg.svd(self.points - c, full_matrices=False)
        local = (self.points - c) @ Vt.T
        lo, hi = np.percentile(local, percentile, 0), np.percentile(local, 100 - percentile, 0)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        return corners @ Vt + c, Vt

    def save(self, path: str) -> None:
        np.savez_compressed(path, points=self.points, descriptors=self.descriptors, desc_point=self.desc_point,
                            name=np.array(self.name), view_desc=self.view_desc, view_point=self.view_point,
                            view_kf=self.view_kf)

    @classmethod
    def load(cls, path: str) -> "ObjectModel":
        d = np.load(path)
        views = (d["view_desc"], d["view_point"], d["view_kf"]) if "view_desc" in d else (None, None, None)
        return cls(d["points"], d["descriptors"], d["desc_point"], str(d["name"]), *views)


def build_model(slam, min_obs: int = 3, max_desc: int = 4, roi: tuple[int, int, int, int] | None = None,
                roi_keyframe: int | None = None, name: str = "object") -> ObjectModel:
    """Turn a finished `vslam.VisualSLAM` map into an ObjectModel.

    roi: (x, y, w, h) in pixels on keyframe `roi_keyframe` (default: the first keyframe);
    only points observed inside it are kept."""
    keep_ids = None
    if roi is not None:
        kid = roi_keyframe if roi_keyframe is not None else next(iter(slam.keyframes))
        kf = slam.keyframes[kid]
        x, y, w, h = roi
        inside = (kf.kps[:, 0] >= x) & (kf.kps[:, 0] < x + w) & (kf.kps[:, 1] >= y) & (kf.kps[:, 1] < y + h)
        keep_ids = set(int(p) for p in kf.pids[inside & (kf.pids >= 0)])
    kf_index = {kid: i for i, kid in enumerate(slam.keyframes)}
    pts, descs, owner = [], [], []
    v_desc, v_point, v_kf = [], [], []
    for p in slam.points.values():
        if p.bad or len(p.obs) < min_obs or (keep_ids is not None and p.id not in keep_ids):
            continue
        i = len(pts)
        pts.append(p.xyz)
        obs = sorted(p.obs.items())
        for kid, kp in obs:
            v_desc.append(slam.keyframes[kid].des[kp])
            v_point.append(i)
            v_kf.append(kf_index[kid])
        # descriptors from keyframes spread over the observation set (different viewpoints)
        pick = np.unique(np.linspace(0, len(obs) - 1, min(max_desc, len(obs))).round().astype(int))
        for j in pick:
            kid, kp = obs[j]
            descs.append(slam.keyframes[kid].des[kp])
            owner.append(i)
    if not pts:
        raise ValueError("no map points qualify for the model (track longer, or lower min_obs)")
    return ObjectModel(np.array(pts), np.array(descs), np.array(owner), name,
                       np.array(v_desc), np.array(v_point), np.array(v_kf))
