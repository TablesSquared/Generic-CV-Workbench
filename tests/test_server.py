import io
import json
import shutil
import subprocess
import time
import zipfile

import pytest

from gcv import plugins
from gcv.plugins.base import Detection
from gcv.server import app as server

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("GCV_DATA_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("GCV_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("GCV_EXPORTS_DIR", str(tmp_path / "exports"))
    (tmp_path / "projects").mkdir()
    (tmp_path / "keep.txt").write_text("keep")
    return server.app.test_client()


@pytest.fixture
def project(client, tmp_path):
    src = tmp_path / "in.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=160x120:rate=10:duration=2", "-pix_fmt", "yuv420p", str(src)], check=True)
    r = client.post("/api/projects?fps=10", data={"video": (io.BytesIO(src.read_bytes()), "../../in.mp4")})
    assert r.status_code == 200, r.json
    return r.json


@pytest.mark.parametrize("pid", ["%2e%2e", "%2e", "..%5c.."])
def test_delete_stays_inside_projects(client, tmp_path, pid):
    assert client.delete(f"/api/projects/{pid}").status_code == 404
    assert (tmp_path / "keep.txt").exists()


def test_bad_fps_is_refused(client):
    r = client.post("/api/projects?fps=0", data={"video": (io.BytesIO(b"x"), "a.mp4")})
    assert r.status_code == 400


@needs_ffmpeg
def test_first_frame_is_zero_and_exports(client, project):
    url = f"/api/projects/{project['id']}"
    assert client.get(f"{url}/frame/0").status_code == 200
    assert client.get(f"{url}/frame/{project['total_frames']}").status_code == 404
    box = {"id": "b", "class_id": 1, "x": 1, "y": 1, "w": 5, "h": 5, "source": "manual"}
    client.put(f"{url}/annotations", json={"classes": [{"id": 1, "name": "a"}], "frames": {"0": [box]}})
    z = zipfile.ZipFile(io.BytesIO(client.get(f"{url}/export").data))
    assert [i["id"] for i in json.loads(z.read("annotations.json"))["images"]] == [0]


@needs_ffmpeg
def test_edits_during_a_run_are_kept(client, project, monkeypatch):
    url = f"/api/projects/{project['id']}"
    box = {"id": "mine", "class_id": 1, "x": 1, "y": 1, "w": 5, "h": 5, "source": "manual"}
    classes = [{"id": 1, "name": "a"}]
    client.put(f"{url}/annotations", json={"classes": classes, "frames": {}})

    class Fake:
        def available(self):
            return True, ""

        def run(self, frames, queries, threshold, progress, on_frame):
            server.app.test_client().put(f"{url}/annotations", json={"classes": classes, "frames": {"3": [box]}})
            on_frame(3, [Detection(class_idx=0, x=2, y=2, w=3, h=3, confidence=0.9)])

    monkeypatch.setattr(plugins, "get", lambda name: Fake())
    job = client.post(f"{url}/infer", json={"model": "fake"}).json["job_id"]
    for _ in range(50):
        if client.get(f"/api/jobs/{job}").json["status"] != "running":
            break
        time.sleep(0.1)
    boxes = client.get(url).json["annotations"]["frames"]["3"]
    assert [b["source"] for b in boxes] == ["manual", "model"]
