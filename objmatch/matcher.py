"""Find an ObjectModel in video frames and estimate its 6-DoF pose (2D-3D matching).

detect  (no prior pose): ORB features of the frame are matched to all model descriptors
        (ratio test), PnP-RANSAC finds a consistent pose, then guided matching around the
        projected model adds correspondences and a robust least-squares refinement
        (Huber, Levenberg-Marquardt) gives the final pose.
track   (pose known in the previous frame): a constant-velocity prediction projects the model
        into the frame and each point is matched only inside a small window around its
        projection, which is faster and finds more matches than global matching.
        If tracking fails, the next frame falls back to detection.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree
from vslam import PinholeCamera
from vslam.features import _POPCOUNT, ORBExtractor
from vslam.geometry import invert_T, make_T, project
from vslam.optimizer import optimize_pose

from .model import ObjectModel


@dataclass
class MatchResult:
    frame_id: int
    timestamp: float
    found: bool
    T_co: np.ndarray | None  # model frame -> camera frame
    n_matches: int  # tentative 2D-3D correspondences
    n_inliers: int
    mode: str  # "detect", "track" or "none"
    inlier_uv: np.ndarray  # undistorted pixel positions of the inlier keypoints
    ms: float


class ObjectMatcher:
    def __init__(self, model: ObjectModel, camera: PinholeCamera, n_features: int = 2000, min_inliers: int = 25,
                 ratio: float = 0.8, max_hamming: int = 64, guided_hamming: int = 50, track_radius: float = 20.0,
                 refine_radius: float = 6.0, ransac_px: float = 4.0, tracking: bool = True, n_candidates: int = 3,
                 seed: int = 0):
        self.model = model
        self.cam = camera
        self.K = camera.K
        self.extractor = ORBExtractor(n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.min_inliers = min_inliers
        self.ratio = ratio
        self.max_hamming = max_hamming
        self.guided_hamming = guided_hamming
        self.track_radius = track_radius
        self.refine_radius = refine_radius
        self.ransac_px = ransac_px
        self.tracking = tracking
        self.n_candidates = n_candidates
        cv2.setRNGSeed(seed)
        self._n_views = int(model.view_kf.max()) + 1 if len(model.view_kf) else 1
        self._view_index = [np.flatnonzero(model.view_kf == k) for k in range(self._n_views)]
        # (N, D, 32): every point's descriptors, padded by repetition, for vectorised min-distance
        n = len(model.points)
        counts = np.bincount(model.desc_point, minlength=n)
        d = max(1, int(counts.max()))
        order = np.argsort(model.desc_point, kind="stable")
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        slot = np.arange(len(order)) - np.repeat(starts, counts)
        self._pad = np.empty((n, d, 32), np.uint8)
        self._pad[model.desc_point[order], slot] = model.descriptors[order]
        for k in range(1, d):  # fill missing slots with the point's first descriptor
            missing = counts <= k
            self._pad[missing, k] = self._pad[missing, 0]
        self._T_prev = None
        self._velocity = np.eye(4)
        self._frame = 0

    def reset(self) -> None:
        self._T_prev = None
        self._velocity = np.eye(4)

    # ------------------------------------------------------------------ API
    def process(self, image: np.ndarray, timestamp: float = 0.0) -> MatchResult:
        t0 = time.perf_counter()
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kps, des = self.extractor.detect(gray)
        raw = np.array([k.pt for k in kps], np.float64).reshape(-1, 2)
        uv = self.cam.undistort_points(raw)
        sigma = np.array([1.2 ** k.octave for k in kps], np.float64)
        out = None
        mode = "none"
        if len(uv) >= self.min_inliers:
            if self.tracking and self._T_prev is not None:
                out = self._track(uv, des, sigma, self._velocity @ self._T_prev)
                mode = "track"
            if out is None:
                out = self._detect(uv, des, sigma)
                mode = "detect"
        if out is None:
            self.reset()
            res = MatchResult(self._frame, timestamp, False, None, 0, 0, "none", np.zeros((0, 2)), 0.0)
        else:
            T, n_match, inl_uv = out
            if self._T_prev is not None:
                self._velocity = T @ invert_T(self._T_prev)
            self._T_prev = T
            res = MatchResult(self._frame, timestamp, True, T, n_match, len(inl_uv), mode, inl_uv, 0.0)
        res.ms = (time.perf_counter() - t0) * 1000
        self._frame += 1
        return res

    # -------------------------------------------------------------- detect
    def _detect(self, uv, des, sigma):
        """Global localisation, like ORB-SLAM's relocalisation: vote for the reference views
        that look most like this frame, then match against one view at a time. Within a single
        view the ratio test is far more selective than against the whole model, where repeated
        textures (keyboards, text) make most correct matches ambiguous."""
        votes = np.zeros(self._n_views, np.int64)
        for m in self.bf.match(des, self.model.view_desc):
            if m.distance <= self.max_hamming:
                votes[self.model.view_kf[m.trainIdx]] += 1
        best = None
        for kf in np.argsort(-votes)[: self.n_candidates]:
            if votes[kf] < self.min_inliers // 2:
                break
            sel = self._view_index[kf]
            q, p = [], []
            for m in self.bf.knnMatch(des, self.model.view_desc[sel], k=2):
                if len(m) == 2 and m[0].distance <= self.max_hamming and m[0].distance < self.ratio * m[1].distance:
                    q.append(m[0].queryIdx)
                    p.append(self.model.view_point[sel[m[0].trainIdx]])
            out = self._pose_from_matches(uv, des, sigma, np.array(q, int), np.array(p, int))
            if out is not None and (best is None or len(out[2]) > len(best[2])):
                best = out
        return best

    def _pose_from_matches(self, uv, des, sigma, q, p):
        if len(q) < self.min_inliers:
            return None
        X = self.model.points[p]
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, uv[q], self.K, None, iterationsCount=300,
                                                 reprojectionError=self.ransac_px, confidence=0.999,
                                                 flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < self.min_inliers:
            return None
        inl = inl.ravel()
        T, mask = optimize_pose(self.K, make_T(cv2.Rodrigues(rvec)[0], tvec.ravel()), X[inl], uv[q[inl]],
                                sigma[q[inl]])
        if mask.sum() < self.min_inliers:
            return None
        return self._refine(uv, des, sigma, T, self.refine_radius, n_tentative=len(q))

    # --------------------------------------------------------------- track
    def _track(self, uv, des, sigma, T_pred):
        q, p = self._guided(uv, des, T_pred, self.track_radius)
        if len(q) < self.min_inliers:
            return None
        X = self.model.points[p]
        rvec, _ = cv2.Rodrigues(T_pred[:3, :3])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, uv[q], self.K, None, rvec.copy(),
                                                 T_pred[:3, 3].reshape(3, 1).copy(), useExtrinsicGuess=True,
                                                 iterationsCount=100, reprojectionError=self.ransac_px,
                                                 confidence=0.99, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inl is None or len(inl) < self.min_inliers:
            return None
        inl = inl.ravel()
        T, mask = optimize_pose(self.K, make_T(cv2.Rodrigues(rvec)[0], tvec.ravel()), X[inl], uv[q[inl]],
                                sigma[q[inl]])
        if mask.sum() < self.min_inliers:
            return None
        return self._refine(uv, des, sigma, T, self.refine_radius, n_tentative=len(q))

    def _refine(self, uv, des, sigma, T, radius, n_tentative):
        """Re-match all model points around their projections with the good pose, then refine."""
        q, p = self._guided(uv, des, T, radius)
        if len(q) < self.min_inliers:
            return None
        T2, mask = optimize_pose(self.K, T, self.model.points[p], uv[q], sigma[q])
        if mask.sum() < self.min_inliers:
            return None
        return T2, max(n_tentative, len(q)), uv[q[mask]]

    def _guided(self, uv, des, T, radius):
        """Match each visible model point to the closest-descriptor keypoint near its projection.
        Returns keypoint indices and point indices (each keypoint used at most once)."""
        P, z = project(self.K, T, self.model.points)
        w, h = self.cam.width, self.cam.height
        vis = np.flatnonzero((z > 0) & (P[:, 0] >= -radius) & (P[:, 0] < w + radius)
                             & (P[:, 1] >= -radius) & (P[:, 1] < h + radius))
        if not len(vis) or not len(uv):
            return np.zeros(0, int), np.zeros(0, int)
        nb = cKDTree(uv).query_ball_point(P[vis], r=radius)
        lens = np.fromiter((len(n) for n in nb), int, len(nb))
        if not lens.sum():
            return np.zeros(0, int), np.zeros(0, int)
        pi = np.repeat(vis, lens)
        kj = np.fromiter((k for n in nb for k in n), int, int(lens.sum()))
        d = _POPCOUNT[np.bitwise_xor(self._pad[pi], des[kj][:, None, :])].sum(-1).min(1).astype(np.int32)
        # best keypoint per point, with a ratio test against the second best
        order = np.lexsort((d, pi))
        pi, kj, d = pi[order], kj[order], d[order]
        first = np.flatnonzero(np.r_[True, pi[1:] != pi[:-1]])
        second = np.full(len(first), 10 ** 6)
        has2 = np.r_[first[1:], len(pi)] - first > 1
        second[has2] = d[first[has2] + 1]
        bd, bk, bp = d[first], kj[first], pi[first]
        ok = (bd <= self.guided_hamming) & (bd < 0.9 * second)
        bd, bk, bp = bd[ok], bk[ok], bp[ok]
        # one point per keypoint: keep the closest descriptor
        order = np.lexsort((bd, bk))
        bk, bp = bk[order], bp[order]
        uniq = np.r_[True, bk[1:] != bk[:-1]]
        return bk[uniq], bp[uniq]
