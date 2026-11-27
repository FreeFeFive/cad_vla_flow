"""Upload inputs, queue real inference, and serve bounded geometry previews."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).with_name("static")
from minimal_cad.runtime import RUNS, freecad_command

DEFAULT_RUNS = RUNS / "cad_web_inference"
CLOUD_SUFFIXES = {".npz", ".npy", ".ply", ".pcd", ".xyz", ".txt", ".csv"}
DEFAULT_TEXT = "create one circular profile on the selected support face and extrude it"
EXAMPLE_DIR = Path(os.environ.get("CAD_VLA_EXAMPLE", ROOT / "data" / "example"))
EXAMPLE = {name: EXAMPLE_DIR / file for name, file in (
    ("current_step", "current.step"),
    ("current_points", "current.npz"),
    ("target_points", "target.npz"),
)}
PHASES = [
    "准备输入",
    "读取当前几何",
    "编码点云与文本",
    "预测建模动作",
    "执行并导出 STEP",
]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    temporary.replace(path)


class JobManager:
    def __init__(self, root=DEFAULT_RUNS, gpu="0", *, start_workers=True):
        self.root, self.gpu = Path(root).resolve(), str(gpu)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1) if start_workers else None
        # Interrupted jobs retain their files and an explicit status after restart.
        for path in self.root.glob("*/state.json"):
            state = json.loads(path.read_text())
            if state.get("status") in {"UPLOADING", "QUEUED", "RUNNING"}:
                state.update(
                    status="FAILED",
                    phase="服务已重启",
                    error="上次运行被中断，可重新提交输入。",
                )
                write_json(path, state)

    def folder(self, job_id):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise HTTPException(404, "任务不存在")
        path = self.root / job_id
        if not (path / "state.json").is_file():
            raise HTTPException(404, "任务不存在")
        return path

    def read(self, job_id):
        with self.lock:
            return json.loads((self.folder(job_id) / "state.json").read_text())

    def update(self, job_id, **changes):
        with self.lock:
            state = self.read(job_id)
            state.update(changes)
            write_json(self.folder(job_id) / "state.json", state)
            return state

    def create(self, text, names):
        job_id = uuid.uuid4().hex
        directory = self.root / job_id
        directory.mkdir()
        (directory / "uploads").mkdir()
        state = {
            "id": job_id,
            "status": "UPLOADING",
            "step": 0,
            "phase": "接收文件",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "filenames": names,
            "text": text,
            "error": None,
            "preview_ready": False,
            "result": None,
        }
        write_json(directory / "state.json", state)
        return state

    def enqueue(self, job_id, inputs):
        write_json(
            self.folder(job_id) / "inputs.json",
            {key: str(value) for key, value in inputs.items()},
        )
        state = self.update(job_id, status="QUEUED", phase="已排队，等待运行")
        if self.pool is not None:
            self.pool.submit(self.run, job_id)
        return state

    def previews(self, directory, inputs, *, result=False):
        request = {
            "inputs": {key: str(value) for key, value in inputs.items()},
            "scene": str(directory / "scene.json"),
            "freecad_cmd": str(freecad_command()),
        }
        if result:
            request["result_step"] = str(directory / "output/result.step")
        path = directory / (
            "preview_result_request.json" if result else "preview_inputs_request.json"
        )
        write_json(path, request)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "inference_web/preview.py"), str(path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=180,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        (
            directory / ("preview_result.log" if result else "preview_inputs.log")
        ).write_text(proc.stdout + proc.stderr)
        if proc.returncode:
            raise RuntimeError("三维预览生成失败，推理文件仍可下载。")

    def run(self, job_id):
        directory = self.folder(job_id)
        inputs = {
            key: Path(value)
            for key, value in json.loads(
                (directory / "inputs.json").read_text()
            ).items()
        }
        state = self.update(job_id, status="RUNNING", phase="准备三维输入预览")
        started = time.monotonic()
        try:
            try:
                self.previews(directory, inputs)
                self.update(job_id, preview_ready=True)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                self.update(job_id, preview_error=str(error))
            command = [
                sys.executable,
                "-u",
                str(ROOT / "infer_paper.py"),
                "--current-step",
                str(inputs["current_step"]),
                "--current-points",
                str(inputs["current_points"]),
                "--target-points",
                str(inputs["target_points"]),
                "--text",
                state["text"],
                "--device",
                "cuda:0",
                "--output-dir",
                str(directory / "output"),
            ]
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": self.gpu,
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            with (directory / "run.log").open("w") as log:
                with subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                ) as process:
                    while process.poll() is None:
                        if time.monotonic() - started > 900:
                            os.killpg(process.pid, signal.SIGTERM)
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGKILL)
                            raise RuntimeError(
                                "运行超时，已停止本次任务。输入和日志已保留。"
                            )
                        text = (directory / "run.log").read_text(errors="replace")[
                            -64000:
                        ]
                        stages = re.findall(r"(?:^|\n)([1-4])/4", text)
                        if stages:
                            step = int(stages[-1])
                            if self.read(job_id)["step"] != step:
                                self.update(job_id, step=step, phase=PHASES[step])
                        time.sleep(0.3)
                    returncode = process.returncode
            summary_path = directory / "output/summary.json"
            summary = (
                json.loads(summary_path.read_text()) if summary_path.is_file() else {}
            )
            if returncode or summary.get("status") != "COMPLETE":
                reason = summary.get("error") or (summary.get("execution") or {}).get(
                    "error"
                )
                if not reason:
                    tail = (
                        (directory / "run.log")
                        .read_text(errors="replace")
                        .strip()
                        .splitlines()
                    )
                    reason = (
                        tail[-1] if tail else "模型未生成有效的 STEP，请查看运行记录。"
                    )
                raise RuntimeError(reason)
            try:
                self.previews(directory, inputs, result=True)
                self.update(job_id, preview_ready=True)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                self.update(job_id, preview_error=str(error))
            execution = summary.get("execution") or {}
            self.update(
                job_id,
                status="SUCCEEDED",
                step=4,
                phase="推理完成",
                result={
                    "action": summary.get("action"),
                    "solid_valid": execution.get("solid_valid"),
                    "elapsed_seconds": round(time.monotonic() - started, 2),
                    "target_STEP_used": summary.get("target_STEP_used", False),
                },
            )
        except Exception as error:
            self.update(
                job_id, status="FAILED", phase="本次运行未完成", error=str(error)
            )

    def public(self, job_id):
        state = self.read(job_id)
        folder = self.folder(job_id)
        state["downloads"] = {
            name: f"/api/jobs/{job_id}/download/{name}"
            for name in (
                "result.step",
                "action.json",
                "prediction.json",
                "summary.json",
            )
            if (folder / "output" / name).is_file()
        }
        state["logs"] = (
            (folder / "run.log").read_text(errors="replace")[-12000:]
            if (folder / "run.log").is_file()
            else ""
        )
        return state


def create_app(
    runs=DEFAULT_RUNS, gpu="0", *, manager=None, upload_limit=256 * 1024 * 1024
):
    jobs = manager or JobManager(runs, gpu)

    @asynccontextmanager
    async def lifespan(app):
        yield
        if jobs.pool is not None:
            jobs.pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="CAD 推理工作台", lifespan=lifespan)
    app.state.jobs = jobs
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
    def config():
        return {
            "model": "论文主模型",
            "gpu": jobs.gpu,
            "default_text": DEFAULT_TEXT,
            "example_available": all(path.is_file() for path in EXAMPLE.values()),
            "example_files": {key: value.name for key, value in EXAMPLE.items()},
            "upload_limit_mb": upload_limit // (1024 * 1024),
        }

    @app.get("/api/jobs")
    def history():
        paths = sorted(
            jobs.root.glob("*/state.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )[:12]
        with jobs.lock:
            return [
                {
                    key: json.loads(path.read_text()).get(key)
                    for key in ("id", "status", "created_at", "filenames")
                }
                for path in paths
            ]

    def validate_text(text):
        if not text.strip() or len(text) > 2000:
            raise HTTPException(400, "请输入建模指令（最多2000个字符）")
        return text.strip()

    @app.post("/api/jobs", status_code=202)
    async def upload_job(
        current_step: UploadFile = File(...),
        current_points: UploadFile = File(...),
        target_points: UploadFile = File(...),
        text: str = Form(...),
    ):
        text = validate_text(text)
        files = {
            "current_step": current_step,
            "current_points": current_points,
            "target_points": target_points,
        }
        names = {
            key: Path((value.filename or "").replace("\\", "/")).name
            for key, value in files.items()
        }
        for key, name in names.items():
            allowed = {".step", ".stp"} if key == "current_step" else CLOUD_SUFFIXES
            if Path(name).suffix.lower() not in allowed:
                raise HTTPException(400, f"{name or key} 的文件格式不支持")
        state = jobs.create(text, names)
        directory, inputs = jobs.folder(state["id"]), {}
        try:
            for key, upload in files.items():
                path = directory / "uploads" / (key + Path(names[key]).suffix.lower())
                size = 0
                with path.open("xb") as target:
                    while chunk := await upload.read(1024 * 1024):
                        size += len(chunk)
                        if size > upload_limit:
                            raise HTTPException(
                                413,
                                f"单个文件不能超过{upload_limit // (1024 * 1024)} MB",
                            )
                        target.write(chunk)
                if not size:
                    raise HTTPException(400, f"{names[key]} 是空文件")
                inputs[key] = path
        except Exception as error:
            jobs.update(
                state["id"], status="FAILED", phase="文件接收失败", error=str(error)
            )
            raise
        finally:
            for file in files.values():
                await file.close()
        return jobs.enqueue(state["id"], inputs)

    @app.post("/api/jobs/example", status_code=202)
    def example_job(text: str = Form(DEFAULT_TEXT)):
        text = validate_text(text)
        if not all(path.is_file() for path in EXAMPLE.values()):
            raise HTTPException(404, "示例文件不可用，请上传自己的输入")
        state = jobs.create(text, {key: value.name for key, value in EXAMPLE.items()})
        return jobs.enqueue(state["id"], EXAMPLE)

    @app.get("/api/jobs/{job_id}")
    def status(job_id: str):
        return jobs.public(job_id)

    @app.get("/api/jobs/{job_id}/scene")
    def scene(job_id: str):
        path = jobs.folder(job_id) / "scene.json"
        if not path.is_file():
            raise HTTPException(404, "预览正在准备")
        return FileResponse(
            path, media_type="application/json", headers={"Cache-Control": "no-store"}
        )

    @app.get("/api/jobs/{job_id}/download/{name}")
    def download(job_id: str, name: str):
        if name not in {
            "result.step",
            "action.json",
            "prediction.json",
            "summary.json",
        }:
            raise HTTPException(404, "文件不存在")
        path = jobs.folder(job_id) / "output" / name
        if not path.is_file():
            raise HTTPException(404, "文件尚未生成")
        return FileResponse(path, filename=name, media_type="application/octet-stream")

    return app
