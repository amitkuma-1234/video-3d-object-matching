"""Drawing helpers: the model's 3D box and axes projected with the estimated pose."""
from __future__ import annotations

import cv2
import numpy as np

from .matcher import MatchResult
from .model import ObjectModel

_EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def _project(X, T, K, dist):
    X = np.asarray(X, np.float64)
    Xc = X @ T[:3, :3].T + T[:3, 3]
    xy = Xc[:, :2] / Xc[:, 2:3]
    # the distortion polynomial is only valid near the field of view; far outside it folds back
    d = dist if np.all(np.abs(xy) < 0.9) else np.zeros(5)
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    uv, _ = cv2.projectPoints(X, rvec, T[:3, 3], K, d)
    return uv.reshape(-1, 2)


def _pt(p):
    return int(np.clip(p[0], -10_000, 10_000)), int(np.clip(p[1], -10_000, 10_000))


def draw_result(image: np.ndarray, res: MatchResult, model: ObjectModel, K: np.ndarray, dist=None,
                box=None) -> np.ndarray:
    out = image.copy()
    dist = np.zeros(5) if dist is None else dist
    if res.found:
        corners, axes = box if box is not None else model.bounding_box()
        Xc = corners @ res.T_co[:3, :3].T + res.T_co[:3, 3]
        if (Xc[:, 2] > 0).all():
            P = _project(corners, res.T_co, K, dist)
            for a, b in _EDGES:
                cv2.line(out, _pt(P[a]), _pt(P[b]), (0, 220, 255), 2, cv2.LINE_AA)
            c = corners.mean(0)
            L = 0.5 * np.linalg.norm(corners[7] - corners[0]) / np.sqrt(3)
            A = _project(np.vstack([c, c + L * axes[0], c + L * axes[1], c + L * axes[2]]), res.T_co, K, dist)
            for i, col in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
                cv2.arrowedLine(out, _pt(A[0]), _pt(A[i + 1]), col, 2, cv2.LINE_AA, tipLength=0.08)
        for u, v in res.inlier_uv.astype(int):
            cv2.circle(out, (u, v), 2, (80, 255, 80), -1)
    label = f"{res.mode.upper()}  inliers {res.n_inliers}  {res.ms:.0f} ms" if res.found else "searching..."
    cv2.rectangle(out, (0, 0), (360, 34), (0, 0, 0), -1)
    cv2.putText(out, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255) if res.found else (0, 170, 255),
                2, cv2.LINE_AA)
    return out
