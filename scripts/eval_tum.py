"""Benchmark on TUM RGB-D: build a model from one sequence, find it in another.

The TUM sequences of one camera (here Freiburg 1) were recorded in the same room with the same
motion-capture system, so their ground-truth poses share one world frame. That gives an exact
test of 3D matching: the reference model is put into that frame once (Sim(3) from the reference
SLAM trajectory to its ground truth); every pose the matcher finds in the *query* video is then
compared with the query's ground truth directly, with no alignment fitted on the query.

    python scripts/eval_tum.py data/rgbd_dataset_freiburg1_xyz data/rgbd_dataset_freiburg1_desk \
        --out results/xyz_to_desk
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vslam import VisualSLAM, tum_camera  # noqa: E402
from vslam.dataset import TUMSequence, associate  # noqa: E402
from vslam.geometry import camera_center, invert_T, quat_to_R, umeyama  # noqa: E402

from objmatch import ObjectMatcher, ObjectModel, build_model  # noqa: E402
from objmatch.viz import draw_result  # noqa: E402


def build_reference(ref_dir, cache):
    if os.path.exists(cache):
        d = np.load(cache)
        return ObjectModel.load(cache.replace(".sim3.npz", ".model.npz")), float(d["s"]), d["R"], d["t"]
    seq = TUMSequence(ref_dir)
    slam = VisualSLAM(tum_camera(seq.name))
    for fd in seq.frames():
        slam.process(fd.image, fd.timestamp)
    slam.global_bundle_adjustment()
    model = build_model(slam, name=seq.name)
    kfs = list(slam.keyframes.values())
    pairs = associate(np.array([k.timestamp for k in kfs]), seq.gt[0])
    src = np.array([camera_center(kfs[i].T_cw) for i, _ in pairs])
    dst = seq.gt[1][[j for _, j in pairs], :3]
    s, R, t = umeyama(src, dst, with_scale=True)
    model.save(cache.replace(".sim3.npz", ".model.npz"))
    np.savez(cache, s=s, R=R, t=t)
    return model, s, R, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("query")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-tracking", action="store_true", help="detect from scratch in every frame")
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ref_name = os.path.basename(os.path.normpath(args.reference))
    t0 = time.perf_counter()
    model, s, R, t = build_reference(args.reference, os.path.join(args.out, f"{ref_name}.sim3.npz"))
    print(f"model: {len(model)} points, {len(model.descriptors)} descriptors ({time.perf_counter() - t0:.0f} s)")

    q = TUMSequence(args.query)
    cam = tum_camera(q.name)
    matcher = ObjectMatcher(model, cam, tracking=not args.no_tracking)
    gt_ts, gt = q.gt
    rows, writer = [], None
    box = model.bounding_box()
    for fd in q.frames():
        r = matcher.process(fd.image, fd.timestamp)
        rows.append(r)
        if args.video:
            vis = draw_result(fd.image, r, model, cam.K, cam.dist, box)
            if writer is None:
                writer = cv2.VideoWriter(os.path.join(args.out, "matching.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                         (vis.shape[1], vis.shape[0]))
            writer.write(vis)
    if writer is not None:
        writer.release()

    # how different is each query view from every reference view? (angle between optical axes, from GT)
    ref_gt = TUMSequence(args.reference).gt[1]
    ref_axes = np.array([quat_to_R(g[3:])[:, 2] for g in ref_gt])
    frame_gt = dict(associate(np.array([r.timestamp for r in rows]), gt_ts))
    view_angle = np.full(len(rows), np.nan)
    for i, j in frame_gt.items():
        axis = quat_to_R(gt[j][3:])[:, 2]
        view_angle[i] = np.degrees(np.arccos(np.clip(ref_axes @ axis, -1, 1)).min())
    found_mask = np.array([r.found for r in rows])
    bins = [(0, 15), (15, 30), (30, 45), (45, 180)]
    by_angle = {}
    for a, b in bins:
        sel = (view_angle >= a) & (view_angle < b)
        by_angle[f"{a}-{b} deg"] = {"frames": int(sel.sum()),
                                    "localized_ratio": round(float(found_mask[sel].mean()), 3) if sel.any() else None}

    found = [r for r in rows if r.found]
    pairs = dict(associate(np.array([r.timestamp for r in found]), gt_ts))
    pos_err, rot_err, est, ref = [], [], [], []
    for i, r in enumerate(found):
        if i not in pairs:
            continue
        T_oc = invert_T(r.T_co)  # camera pose in the model (reference SLAM) frame
        c = s * R @ T_oc[:3, 3] + t  # -> ground-truth world frame
        R_wc = R @ T_oc[:3, :3]
        g = gt[pairs[i]]
        pos_err.append(np.linalg.norm(c - g[:3]))
        dR = R_wc.T @ quat_to_R(g[3:])
        rot_err.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        est.append(c)
        ref.append(g[:3])
    pos_err, rot_err = np.array(pos_err), np.array(rot_err)
    summary = {
        "reference": ref_name,
        "query": q.name,
        "tracking": not args.no_tracking,
        "model_points": len(model),
        "frames": len(rows),
        "localized": len(found),
        "localized_ratio": round(len(found) / len(rows), 4),
        "position_error_cm": {"median": round(float(np.median(pos_err)) * 100, 2),
                              "mean": round(float(pos_err.mean()) * 100, 2),
                              "rmse": round(float(np.sqrt(np.mean(pos_err ** 2))) * 100, 2),
                              "p90": round(float(np.percentile(pos_err, 90)) * 100, 2)},
        "rotation_error_deg": {"median": round(float(np.median(rot_err)), 2),
                               "p90": round(float(np.percentile(rot_err, 90)), 2)},
        "within_5cm_5deg": round(float(np.mean((pos_err < 0.05) & (rot_err < 5))), 4),
        "localized_by_view_angle": by_angle,
        "ms_per_frame": round(float(np.mean([r.ms for r in rows])), 1),
        "ms_median_tracked_frame": round(float(np.median([r.ms for r in rows if r.mode == "track"] or [0])), 1),
        "ms_median_other_frame": round(float(np.median([r.ms for r in rows if r.mode != "track"] or [0])), 1),
        "detect_frames": sum(r.mode == "detect" for r in found),
        "track_frames": sum(r.mode == "track" for r in found),
    }
    with open(os.path.join(args.out, "eval.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez(os.path.join(args.out, "positions.npz"), est=np.array(est), gt=np.array(ref), gt_all=gt[:, :3],
             found=found_mask, view_angle=view_angle)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
