"""Exercise upload boundaries, durable jobs and actual output routing."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from inference_web.server import DEFAULT_TEXT, JobManager, create_app, write_json


@pytest.fixture
def web(tmp_path):
    manager = JobManager(tmp_path / "jobs", start_workers=False)
    with TestClient(create_app(manager=manager)) as client:
        yield client, manager


def upload_files(step_name="part.step", point_bytes=None):
    if point_bytes is None:
        buffer = io.BytesIO()
        np.savez(
            buffer, points=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        )
        point_bytes = buffer.getvalue()
    return {
        "current_step": (step_name, b"ISO-10303-21;", "application/octet-stream"),
        "current_points": ("current.npz", point_bytes, "application/octet-stream"),
        "target_points": ("target.npz", point_bytes, "application/octet-stream"),
    }


def test_home_and_local_assets_do_not_require_model_loading(web):
    client, _ = web
    page = client.get("/")
    assert page.status_code == 200 and "CAD 推理工作台" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/viewer.js").status_code == 200
    assert client.get("/api/config").json()["model"] == "论文主模型"


def test_upload_preserves_file_content_and_isolates_client_filenames(web):
    client, manager = web
    files = upload_files(step_name="../../other/part.step")
    response = client.post("/api/jobs", data={"text": DEFAULT_TEXT}, files=files)
    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "QUEUED" and job["filenames"]["current_step"] == "part.step"
    inputs = json.loads((manager.folder(job["id"]) / "inputs.json").read_text())
    for role, path in inputs.items():
        assert Path(path).is_relative_to(manager.folder(job["id"]) / "uploads")
        assert Path(path).read_bytes() == files[role][1]
    assert client.get(f"/api/jobs/{job['id']}").json()["downloads"] == {}
    assert client.get("/api/jobs").json()[0]["id"] == job["id"]


@pytest.mark.parametrize(
    "text, filename", [("", "part.step"), (" ", "part.step"), (DEFAULT_TEXT, "part.py")]
)
def test_invalid_inputs_are_rejected_before_queueing(web, text, filename):
    client, manager = web
    response = client.post(
        "/api/jobs", data={"text": text}, files=upload_files(filename)
    )
    assert response.status_code in (400, 422)
    assert not list(manager.root.glob("*/state.json"))


def test_empty_and_oversized_files_are_not_run(tmp_path):
    manager = JobManager(tmp_path / "jobs", start_workers=False)
    with TestClient(create_app(manager=manager, upload_limit=32)) as client:
        response = client.post(
            "/api/jobs",
            data={"text": DEFAULT_TEXT},
            files=upload_files(point_bytes=b"x" * 33),
        )
        assert response.status_code == 413
        response = client.post(
            "/api/jobs",
            data={"text": DEFAULT_TEXT},
            files=upload_files(point_bytes=b""),
        )
        assert response.status_code == 400
    assert all(
        json.loads(p.read_text())["status"] == "FAILED"
        for p in manager.root.glob("*/state.json")
    )


def test_result_downloads_and_scene_are_bound_to_the_job(web):
    client, manager = web
    job = manager.create(DEFAULT_TEXT, {})
    directory = manager.folder(job["id"])
    (directory / "output").mkdir()
    (directory / "output/result.step").write_bytes(b"generated STEP")
    write_json(
        directory / "scene.json", {"result_mesh": {"vertices": [], "triangles": []}}
    )
    response = client.get(f"/api/jobs/{job['id']}").json()
    assert set(response["downloads"]) == {"result.step"}
    assert client.get(response["downloads"]["result.step"]).content == b"generated STEP"
    assert client.get(f"/api/jobs/{job['id']}/download/inputs.json").status_code == 404
    assert (
        client.get(f"/api/jobs/{job['id']}/scene").json()["result_mesh"]["vertices"]
        == []
    )
    assert client.get("/api/jobs/not-a-job").status_code == 404


@pytest.mark.parametrize("status", ["UPLOADING", "QUEUED", "RUNNING"])
def test_restart_marks_interrupted_jobs_without_removing_files(tmp_path, status):
    manager = JobManager(tmp_path, start_workers=False)
    job = manager.create(DEFAULT_TEXT, {})
    manager.update(job["id"], status=status)
    original = manager.folder(job["id"]) / "uploads/original.step"
    original.write_text("original")
    restarted = JobManager(tmp_path, start_workers=False)
    assert restarted.read(job["id"])["status"] == "FAILED"
    assert original.read_text() == "original"
