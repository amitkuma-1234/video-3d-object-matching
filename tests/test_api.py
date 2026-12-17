import io
import os
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient
from vslam.synthetic import BoxRoom, default_camera, orbit_trajectory

from objmatch.api import app

client = TestClient(app)


def write_video(path, poses, room, cam):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (cam.width, cam.height))
    for T in poses:
        vw.write(room.render(cam, T)[0])
    vw.release()


def wait(job_id, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/jobs/{job_id}").json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.5)
    raise TimeoutError(job_id)


def test_health_and_validation():
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/models", files={"video": ("a.txt", io.BytesIO(b"x"), "text/plain")})
    assert r.status_code == 415
    r = client.post("/match", files={"video": ("a.mp4", io.BytesIO(b"x"), "video/mp4")}, data={"model_id": "nope"})
    assert r.status_code == 404
    assert client.get("/jobs/nope").status_code == 404


def test_build_then_match(tmp_path):
    cam, room = default_camera(), BoxRoom(seed=7)
    hfov = str(float(np.degrees(2 * np.arctan(cam.width / 2 / cam.fx))))
    ref = os.path.join(tmp_path, "ref.mp4")
    write_video(ref, orbit_trajectory(120, radius=0.6), room, cam)
    with open(ref, "rb") as f:
        r = client.post("/models", files={"video": ("ref.mp4", f, "video/mp4")}, data={"hfov": hfov})
    assert r.status_code == 202
    model = wait(r.json()["id"])
    assert model["status"] == "done", model
    assert "model.npz" in model["artifacts"]

    query = os.path.join(tmp_path, "query.mp4")
    write_video(query, orbit_trajectory(120, radius=0.4, height=0.3)[::3], room, cam)
    with open(query, "rb") as f:
        r = client.post("/match", files={"video": ("q.mp4", f, "video/mp4")},
                        data={"model_id": model["id"], "hfov": hfov})
    assert r.status_code == 202
    job = wait(r.json()["id"])
    assert job["status"] == "done", job
    assert job["result"]["found_ratio"] > 0.8
    assert client.get(f"/jobs/{job['id']}/matching.mp4").status_code == 200
