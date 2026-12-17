"""Command line interface.

    # 1. scan the object: walk around it, optionally restrict to a box on the first keyframe
    python -m objmatch build reference.mp4 --out mug.npz --hfov 68 [--roi 400,200,300,250]
    # 2. find it in another video: writes poses (TUM format) and an annotated video
    python -m objmatch match query.mp4 --model mug.npz --hfov 68 --out results/query
    # 3. 3D-3D: register two point clouds / meshes (e.g. two reconstructions)
    python -m objmatch register scan_a.ply scan_b.ply
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
from vslam import PinholeCamera, VisualSLAM
from vslam.dataset import ImageFolder, VideoSource
from vslam.evaluate import trajectory_to_tum

from .matcher import ObjectMatcher
from .model import ObjectModel, build_model
from .viz import draw_result


def _source(path):
    return ImageFolder(path) if os.path.isdir(path) else VideoSource(path)


def _camera(src, args):
    h, w = next(src.frames(0, 1)).image.shape[:2]
    if args.fx:
        k = getattr(src, "scale", 1.0)  # intrinsics are given for the original resolution
        return PinholeCamera(w, h, args.fx * k, args.fx * k, w / 2, h / 2)
    return PinholeCamera.from_video(w, h, args.hfov)


def cmd_build(args):
    src = _source(args.video)
    slam = VisualSLAM(_camera(src, args))
    for fd in src.frames(0, args.stop):
        slam.process(fd.image, fd.timestamp)
    if len(slam.keyframes) < 3:
        raise SystemExit("SLAM did not initialise: move the camera sideways around the object")
    slam.global_bundle_adjustment()
    roi = tuple(int(v) for v in args.roi.split(",")) if args.roi else None
    model = build_model(slam, min_obs=args.min_obs, roi=roi, name=os.path.basename(args.video))
    model.save(args.out)
    print(json.dumps({"model": args.out, "points": len(model), "descriptors": len(model.descriptors),
                      "keyframes": len(slam.keyframes)}, indent=2))


def cmd_match(args):
    model = ObjectModel.load(args.model)
    src = _source(args.video)
    cam = _camera(src, args)
    m = ObjectMatcher(model, cam, tracking=not args.no_tracking, min_inliers=args.min_inliers)
    os.makedirs(args.out, exist_ok=True)
    writer, poses, found, n, ms = None, [], 0, 0, []
    box = model.bounding_box()
    for fd in src.frames(0, args.stop):
        r = m.process(fd.image, fd.timestamp)
        n += 1
        ms.append(r.ms)
        if r.found:
            found += 1
            poses.append((fd.timestamp, r.T_co))
        vis = draw_result(fd.image, r, model, cam.K, cam.dist, box)
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(args.out, "matching.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     getattr(src, "fps", 30.0), (vis.shape[1], vis.shape[0]))
        writer.write(vis)
    if writer is not None:
        writer.release()
    with open(os.path.join(args.out, "camera_poses_tum.txt"), "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw: camera pose in the MODEL frame (camera-to-model)\n")
        f.write("\n".join(trajectory_to_tum(poses)) + "\n")
    summary = {"frames": n, "found": found, "found_ratio": round(found / max(n, 1), 4),
               "ms_per_frame": round(float(np.mean(ms)), 1) if ms else None}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def cmd_register(args):
    import open3d as o3d

    from .register import register

    def load(p):
        if p.endswith(".npz"):
            return ObjectModel.load(p).points
        m = o3d.io.read_triangle_mesh(p)
        if len(m.triangles):
            return np.asarray(m.sample_points_uniformly(50_000).points)
        return np.asarray(o3d.io.read_point_cloud(p).points)

    r = register(load(args.source), load(args.target), voxel=args.voxel)
    print(json.dumps({"transform_source_to_target": np.round(r.transform, 6).tolist(), "scale": r.scale,
                      "fitness": r.fitness, "inlier_rmse": r.inlier_rmse}, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="objmatch", description="3D object matching in videos")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "match"):
        p = sub.add_parser(name)
        p.add_argument("video", help="video file or folder of images")
        p.add_argument("--hfov", type=float, default=65.0, help="horizontal field of view when fx is unknown")
        p.add_argument("--fx", type=float, help="focal length in pixels (original resolution)")
        p.add_argument("--stop", type=int, default=None, help="only use the first N frames")
    b = sub.choices["build"]
    b.add_argument("--out", default="model.npz")
    b.add_argument("--roi", help="x,y,w,h box on the first keyframe: keep only this object")
    b.add_argument("--min-obs", type=int, default=3)
    m = sub.choices["match"]
    m.add_argument("--model", required=True)
    m.add_argument("--out", default="results")
    m.add_argument("--min-inliers", type=int, default=25)
    m.add_argument("--no-tracking", action="store_true")
    r = sub.add_parser("register")
    r.add_argument("source")
    r.add_argument("target")
    r.add_argument("--voxel", type=float, default=0.05, help="voxel size after normalising each cloud to unit size")
    args = ap.parse_args(argv)
    {"build": cmd_build, "match": cmd_match, "register": cmd_register}[args.cmd](args)


if __name__ == "__main__":
    main()
