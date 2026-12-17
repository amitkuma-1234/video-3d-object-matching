# Video 3D Object Matching: find a scanned 3D model in a new video, with its 6-DoF pose

[![ci](https://github.com/amitkuma-1234/video-3d-object-matching/actions/workflows/ci.yml/badge.svg)](https://github.com/amitkuma-1234/video-3d-object-matching/actions/workflows/ci.yml)

Scan an object or a scene once with a phone video, and the result is a **3D model**: map points plus ORB
descriptors from many viewpoints. After that, the system **finds the model in any other video** and reports the camera's 6-DoF pose
relative to it, frame by frame. It covers both kinds of 3D matching:

* **2D-3D (video ↔ model)**: features in each video frame are matched to the 3D model points, then the pose comes from PnP-RANSAC
  plus Levenberg-Marquardt refinement. A tracking mode follows the object between frames.
* **3D-3D (model ↔ model)**: two reconstructions with different, unknown scales are registered with FPFH
  features, RANSAC over a similarity transform and ICP.

The models are built with my own monocular SLAM
([monocular-visual-slam](https://github.com/amitkuma-1234/monocular-visual-slam)), and the whole pipeline runs on the
CPU. A FastAPI service and a CLI are included.

<p align="center"><img src="docs/matching.gif" width="560" alt="model of the fr1_xyz scene found in the fr1_desk video"></p>
<p align="center"><sub>A model built from TUM <code>fr1_xyz</code>, found in the separate <code>fr1_desk</code> video.
Yellow: model bounding box; RGB: model axes; green: inlier matches. "searching…" means the view is too
different from anything in the model (see the results below).</sub></p>

## Results (real data, no tuning on the query)

The TUM RGB-D Freiburg-1 sequences were filmed in the same office and share one motion-capture frame. That allows an exact test:
the model from sequence A is put into the mocap frame once, and every pose found in sequence B is compared
with B's ground truth, **without fitting any alignment on B**.

| Model built from → matched in | Frames localised | Position error (median / p90) | Rotation error (median) | Within 5 cm & 5° | Time per frame |
|---|---|---|---|---|---|
| `fr1_xyz` → `fr1_desk` | 209 / 613 (34 %) | **1.89 cm** / 3.83 cm | **1.08°** | 94 % | 131 ms |
| `fr1_desk` → `fr1_xyz` | 788 / 798 (**98.8 %**) | 4.97 cm / 13.3 cm | 2.16° | 52 % | 194 ms |

<p align="center"><img src="docs/eval_xyz_to_desk.png" width="900" alt="estimated vs ground-truth camera positions and localisation rate by viewing angle"></p>

**Reading the numbers.** The `fr1_xyz` model only contains what a camera sliding along one table edge sees. The
`fr1_desk` video walks around the desk, so in most of its frames the object is seen from a side that the model
never saw. The right-hand plot shows this: when the query view is within 15° of a model view, 81 % of frames are
localised. Beyond 45° the rate is 0 %, which is the expected limit of ORB descriptors. Viewpoint coverage matters more than anything else.
In the other direction, the `fr1_desk` model covers every view in `fr1_xyz`, and 98.8 % of frames are
localised. That model is larger and its SLAM map has more drift, so the position error is higher.

Machine: Intel i5-13450HX, Python 3.11, CPU only; 640×480 frames. Reproduce with `scripts/eval_tum.py`
(see below).

## How it works

```mermaid
flowchart LR
    subgraph Build["1 · build the model (reference video)"]
        A[video] --> B[monocular SLAM<br/>ORB + bundle adjustment]
        B --> C[map points seen ≥3×<br/>+ up to 4 descriptors each<br/>+ per-keyframe 'views']
    end
    subgraph Match["2 · match (any new video)"]
        D[frame] --> E{tracking?}
        E -- no --> F[vote for the most similar<br/>keyframe views]
        F --> G[ratio-test matching<br/>in the top 3 views]
        E -- yes --> H[guided matching around<br/>the predicted projections]
        G --> I[EPnP + RANSAC]
        H --> I
        I --> J[LM pose refinement<br/>+ guided re-matching]
        J --> K[6-DoF pose T_co]
    end
    C --> F
    C --> H
```

| File | What it does |
|---|---|
| [`objmatch/model.py`](objmatch/model.py) | `build_model`: keeps the well-observed SLAM points, several descriptors per point, and which keyframe each descriptor came from; an optional ROI on a keyframe restricts the model to one object; PCA bounding box; save/load `.npz` |
| [`objmatch/matcher.py`](objmatch/matcher.py) | `ObjectMatcher`: detection (keyframe voting → per-view ratio test → PnP-RANSAC → refinement) and tracking (constant-velocity prediction → guided matching); refuses poses with too few inliers |
| [`objmatch/register.py`](objmatch/register.py) | 3D-3D similarity registration: normalisation, FPFH, RANSAC with scale, ICP, several relative-scale hypotheses scored by fitness |
| [`objmatch/viz.py`](objmatch/viz.py) | Draws box, axes and inliers onto frames |
| [`objmatch/api.py`](objmatch/api.py) | FastAPI service: upload a video → model; upload a video + model id → poses + annotated video |
| [`scripts/eval_tum.py`](scripts/eval_tum.py) | The benchmark above |

## Run it

```bash
pip install -r requirements.txt          # installs my vslam package from GitHub too

# scan: walk around the object (horizontal FOV of your phone camera, ~65-70°)
python -m objmatch build scan.mp4 --out mug.npz --hfov 68 --roi 400,200,300,250
# find it in another video -> camera_poses_tum.txt, matching.mp4, summary.json
python -m objmatch match other.mp4 --model mug.npz --hfov 68 --out results/other
# register two reconstructions (any scale), e.g. two meshes from realtime-3d-reconstruction
python -m objmatch register scan_a.ply scan_b.ply
```

API: `uvicorn objmatch.api:app`, then

```bash
curl -F video=@scan.mp4 localhost:8000/models            # -> {"job_id": ...}; the model id is the job id
curl -F video=@other.mp4 -F model_id=<id> localhost:8000/match
curl localhost:8000/jobs/<job_id>                        # status, progress, artifact links
```

Docker: `docker build -t objmatch . && docker run -p 8000:8000 objmatch`.

Benchmark (needs the TUM `fr1_xyz` and `fr1_desk` sequences, e.g. via `scripts/download_tum.py` in
monocular-visual-slam):

```bash
python scripts/eval_tum.py data/rgbd_dataset_freiburg1_xyz data/rgbd_dataset_freiburg1_desk --out results/xyz_to_desk --video
python scripts/plot_eval.py results/xyz_to_desk docs/eval_xyz_to_desk.png     # needs matplotlib
```

## Tests

```bash
pip install -r requirements-dev.txt && pytest -q
```

7 tests. Synthetic scenes are rendered with known poses, then the tests check:

* detection from scratch and tracking both recover the true pose
* the matcher does **not** report a pose for a video in which the object is absent (no hallucinated detections)
* the model save/load round-trip works
* 3D-3D registration recovers a similarity transform with scale 0.37 under noise and partial overlap
* the API validates its inputs and runs end to end: build a model, then match against it

CI runs ruff, the tests and a Docker health check.

## What I learned building it

* **A ratio test with several descriptors per point needs care.** Each model point stores up to 4 descriptors,
  one per viewpoint. My first ratio test compared the best and second-best *descriptor*, so it rejected almost every good match:
  the runner-up was usually the same point seen from another angle. The second-best now has to come from a
  different point.
* **Retrieval before matching.** Matching a frame against all model descriptors at once (up to 4 per point) found the object
  too rarely. ORB-SLAM's relocalisation does it differently: first vote for the keyframes that share the most
  descriptors with the frame, then match only within those views. With that change, detection from scratch worked far more often.
* **Measure what you claim.** The breakdown by viewing angle came from asking *why* only 34 % of `fr1_desk` was
  localised. It showed that the failures are viewpoint coverage, not a bug, and that this is what to tell a
  user: scan the object from all sides.
* **Scale ambiguity in 3D-3D.** Normalising both clouds to unit size only works when they cover the same area.
  With partial overlap, the scale guess was off by almost 20 % (0.44 instead of 0.37) and RANSAC failed, so the registration now tries a few relative
  scales and keeps the best by fitness. The same experiment taught me the limit: two real reconstructions
  that share under ~20 % of their surface did not register reliably, so no number for that case is reported here.

## Limitations

* ORB descriptors are not view-invariant beyond about 30–45°, so a model only matches from the sides that were
  scanned. A learned descriptor (e.g. SuperPoint + LightGlue) would widen this, at the cost of a GPU.
* Texture-less objects give too few features. The method suits textured objects and scenes.
* Built for CPU and clarity, not speed: 130–190 ms per frame in Python.

## Credits and licence

TUM RGB-D benchmark (Sturm et al., IROS 2012), CC BY 4.0. Ideas from ORB-SLAM (keyframe-voting
relocalisation) and from FPFH (Rusu et al., 2009) as implemented in Open3D. All code here is my own, under the
MIT licence.
