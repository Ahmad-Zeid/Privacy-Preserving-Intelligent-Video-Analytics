"""The API: upload a video, follow its job, get its results. Also serves the dashboard at /.

python -m serving.api   (settings: configs/serving.yaml)

POST /jobs            upload a video (form field `video`; optional `start_s`, `end_s` in seconds)
GET  /jobs            all jobs, newest first
GET  /jobs/{id}       one job: queued, running, done or failed, with timings when done
GET  /jobs/{id}/events, /ownership, /tracks    the pipeline's results as JSON lists
GET  /jobs/{id}/video the annotated, head-blurred video
DELETE /jobs/{id}     remove a job and its results (also the copy in S3)
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Any

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from serving.api.jobs import Jobs
from serving.api.store import S3Store

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/serving.yaml"
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def track_classes(tracks_file: Path) -> dict[str, str]:
    """{track id: class} of one video, e.g. {"7": "person", "3": "backpack"}: a few KB.

    The dashboard needs only this from tracks.jsonl (tens of MB: every box and keypoint of every
    frame), so it is worked out once, saved next to it and read from there afterwards."""
    cache = tracks_file.with_name("classes.json")
    if cache.exists():
        return json.loads(cache.read_text())
    classes: dict[str, str] = {}
    with tracks_file.open() as f:
        for line in f:
            if line.strip():
                for t in json.loads(line)["tracks"]:
                    classes[str(t["track_id"])] = t["cls"]
    cache.write_text(json.dumps(classes))
    return classes


def create_app(cfg: dict[str, Any] | None = None, run=None) -> FastAPI:
    cfg = cfg or yaml.safe_load(CONFIG.read_text())
    if run is None:
        from serving.pipeline.run import run  # heavy: loads the models' code
    root = Path(cfg["jobs_dir"])
    root = root if root.is_absolute() else REPO / root
    bucket = os.environ.get("FACEBLIND_RESULTS_BUCKET")  # set on AWS: a copy of results in S3
    store = S3Store(bucket) if bucket else None
    jobs = Jobs(root, run, cfg["keep_upload"], cfg["web_video"], store)
    app = FastAPI(title="Face-blind video analytics")

    def found(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "no such job")
        return job

    def result(job_id: str, name: str) -> Path:
        found(job_id)
        path = jobs.file(job_id, name)
        if not path:
            raise HTTPException(409, "the job is not done yet, or failed")
        return path

    @app.post("/jobs", status_code=201)
    def upload(
        video: Annotated[UploadFile, File()],
        start_s: Annotated[float, Form()] = 0.0,
        end_s: Annotated[float | None, Form()] = None,
    ) -> dict[str, Any]:
        if Path(video.filename or "").suffix.lower() not in VIDEO_TYPES:
            raise HTTPException(415, f"send a video: {', '.join(sorted(VIDEO_TYPES))}")
        limit = cfg["max_upload_mb"] * 2**20
        with tempfile.NamedTemporaryFile(delete=False, dir=jobs.root) as tmp:
            shutil.copyfileobj(video.file, tmp, 2**20)
            size = tmp.tell()
        if size > limit:
            Path(tmp.name).unlink()
            raise HTTPException(413, f"the limit is {cfg['max_upload_mb']} MB")
        return jobs.create(video.filename, Path(tmp.name), start_s, end_s)

    @app.get("/jobs")
    def all_jobs() -> list[dict[str, Any]]:
        return jobs.list()

    @app.get("/jobs/{job_id}")
    def one_job(job_id: str) -> dict[str, Any]:
        return found(job_id)

    @app.delete("/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str) -> None:
        found(job_id)
        if not jobs.delete(job_id):
            raise HTTPException(409, "it is being processed; delete it when it is done")

    @app.get("/jobs/{job_id}/{kind}")
    def results(job_id: str, kind: str):
        if kind == "video":
            web = jobs.file(job_id, "annotated_web.mp4")
            return FileResponse(web or result(job_id, "annotated.mp4"), media_type="video/mp4")
        if kind == "classes":
            return track_classes(result(job_id, "tracks.jsonl"))
        if kind not in ("events", "ownership", "tracks"):
            raise HTTPException(404, "ask for events, ownership, tracks, classes or video")
        with result(job_id, f"{kind}.jsonl").open() as f:
            return [json.loads(line) for line in f if line.strip()]

    app.mount("/", StaticFiles(directory=REPO / "serving/dashboard", html=True), name="dashboard")
    return app
