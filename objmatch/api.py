"""REST API: upload a reference video to build a 3D model, then find it in other videos.

    uvicorn objmatch.api:app --port 8000
    curl -F "video=@mug_scan.mp4" -F "hfov=68" localhost:8000/models          -> {"id": "m-..."}
    curl -F "video=@kitchen.mp4" -F "model_id=m-..." localhost:8000/match     -> {"id": "j-..."}
    curl localhost:8000/jobs/j-...                                            -> status, found ratio, poses
    curl -O localhost:8000/jobs/j-.../matching.mp4
Jobs run one at a time on a background worker.
"""
from __future__ import annotations

import os
import queue
import shutil
import tempfile
import threading
import uuid
from types import SimpleNamespace

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

app = FastAPI(title="3D object matching in videos", version="1.0.0")
WORK = os.environ.get("OBJMATCH_WORKDIR", os.path.join(tempfile.gettempdir(), "objmatch_jobs"))
MAX_FRAMES = int(os.environ.get("OBJMATCH_MAX_FRAMES", "1800"))
ARTIFACTS = {"model.npz", "matching.mp4", "summary.json", "camera_poses_tum.txt"}
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm")

JOBS: dict[str, dict] = {}
_queue: queue.Queue = queue.Queue()
_worker: threading.Thread | None = None
_lock = threading.Lock()


def _run(job_id: str, kind: str, video: str, hfov: float, model_path: str | None) -> None:
    from . import __main__ as cli

    job = JOBS[job_id]
    out = os.path.join(WORK, job_id)
    os.makedirs(out, exist_ok=True)
    job["status"] = "running"
    try:
        common = dict(video=video, hfov=hfov, fx=None, stop=MAX_FRAMES)
        if kind == "build":
            cli.cmd_build(SimpleNamespace(**common, out=os.path.join(out, "model.npz"), roi=None, min_obs=3))
        else:
            cli.cmd_match(SimpleNamespace(**common, model=model_path, out=out, min_inliers=25, no_tracking=False))
        job.update(status="done", artifacts={a: f"/jobs/{job_id}/{a}" for a in ARTIFACTS
                                             if os.path.exists(os.path.join(out, a))})
        if kind == "match":
            import json

            with open(os.path.join(out, "summary.json")) as f:
                job["result"] = json.load(f)
    except (Exception, SystemExit) as e:  # reported through the job status
        job.update(status="failed", error=str(e))
    finally:
        try:
            os.remove(video)
        except OSError:
            pass


def _loop() -> None:
    while True:
        args = _queue.get()
        try:
            _run(*args)
        finally:
            _queue.task_done()


def _submit(kind: str, video: UploadFile, hfov: float, model_path: str | None = None) -> dict:
    global _worker
    name = os.path.basename(video.filename or "upload.mp4")
    if not (video.content_type or "").startswith("video/") and not name.lower().endswith(VIDEO_EXT):
        raise HTTPException(415, "upload a video file")
    if not 20.0 <= hfov <= 150.0:
        raise HTTPException(422, "hfov must be between 20 and 150 degrees")
    os.makedirs(WORK, exist_ok=True)
    job_id = ("m-" if kind == "build" else "j-") + uuid.uuid4().hex[:10]
    path = os.path.join(WORK, f"{job_id}_{name}")
    with open(path, "wb") as f:
        shutil.copyfileobj(video.file, f)
    JOBS[job_id] = {"id": job_id, "kind": kind, "status": "queued"}
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_loop, daemon=True)
            _worker.start()
    _queue.put((job_id, kind, path, hfov, model_path))
    return {"id": job_id, "status": "queued", "poll": f"/jobs/{job_id}"}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "queued": _queue.qsize()}


@app.post("/models", status_code=202)
def build(video: UploadFile = File(...), hfov: float = Form(65.0)) -> dict:
    """Build a 3D model (points + descriptors) from a video that moves around the object."""
    return _submit("build", video, hfov)


@app.post("/match", status_code=202)
def match(video: UploadFile = File(...), model_id: str = Form(...), hfov: float = Form(65.0)) -> dict:
    """Find a previously built model in a video: 6-DoF pose per frame + annotated video."""
    m = JOBS.get(model_id)
    if m is None or m.get("kind") != "build":
        raise HTTPException(404, "unknown model_id")
    if m["status"] != "done":
        raise HTTPException(409, f"model is {m['status']}")
    return _submit("match", video, hfov, os.path.join(WORK, model_id, "model.npz"))


@app.get("/jobs/{job_id}")
def job(job_id: str) -> dict:
    if job_id not in JOBS:
        raise HTTPException(404, "unknown job")
    return JOBS[job_id]


@app.get("/jobs/{job_id}/{artifact}")
def artifact(job_id: str, artifact: str):
    if job_id not in JOBS or artifact not in ARTIFACTS:
        raise HTTPException(404, "not found")
    path = os.path.join(WORK, job_id, artifact)
    if not os.path.exists(path):
        raise HTTPException(404, "not ready")
    return FileResponse(path, filename=artifact)
