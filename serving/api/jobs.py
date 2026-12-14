"""Jobs: uploaded videos waiting for, going through, or done with the pipeline, one at a time.

Each job is a folder: the upload, the pipeline's results, and job.json with its status, so the list
survives a restart. No web code here, so it can be tested on its own.
"""

from __future__ import annotations

import json
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

ID = re.compile(r"[0-9a-f]{12}")


class Jobs:
    def __init__(
        self,
        root: str | Path,
        run: Callable[..., dict],
        keep_upload: bool = False,
        web_video: bool = True,
        store=None,
    ):
        """`run(video, out_dir, start_s, end_s)` is the pipeline (serving.pipeline.run.run).
        `store` (S3Store) keeps a copy of finished jobs, and brings them back on a new server."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.run, self.keep_upload, self.web_video = run, keep_upload, web_video
        self.lock, self.todo, self.store = threading.Lock(), queue.Queue(), store
        if store:
            store.restore(self.root)
        for job in self.list():  # after a restart: requeue what never finished
            if job["status"] in ("queued", "running"):
                self._update(job["id"], status="queued", started=None)
                self.todo.put(job["id"])
        threading.Thread(target=self._work, daemon=True).start()

    def create(self, name: str, upload: Path, start_s: float = 0.0, end_s: float | None = None):
        """Take ownership of an uploaded file and queue it. Returns the job."""
        job_id = uuid.uuid4().hex[:12]
        folder = self.root / job_id
        folder.mkdir()
        # The file name becomes the video's id in the results, so keep it, minus unsafe characters.
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._")[:100] or "video"
        video = folder / f"{stem}{Path(name).suffix.lower()[:8]}"
        shutil.move(upload, video)
        job = {"id": job_id, "name": Path(name).name, "status": "queued", "created": time.time()}
        job |= {"start_s": start_s, "end_s": end_s, "video": video.name}
        self._write(job)
        self.todo.put(job_id)
        return job

    def get(self, job_id: str) -> dict[str, Any] | None:
        if not ID.fullmatch(job_id) or not (self.root / job_id / "job.json").exists():
            return None
        return json.loads((self.root / job_id / "job.json").read_text())

    def list(self) -> list[dict[str, Any]]:
        jobs = (self.get(p.name) for p in self.root.iterdir() if ID.fullmatch(p.name))
        return sorted((j for j in jobs if j), key=lambda j: -j["created"])

    def file(self, job_id: str, name: str) -> Path | None:
        """A result file of a finished job (tracks.jsonl, events.jsonl, ...), if it exists."""
        job = self.get(job_id)
        path = self.root / job_id / name if job else None
        return path if path and path.is_file() and job["status"] == "done" else None

    def delete(self, job_id: str) -> bool:
        """Remove a job and its results, here and in S3. A running job can't be deleted."""
        job = self.get(job_id)
        if not job or job["status"] == "running":
            return False
        with self.lock:
            shutil.rmtree(self.root / job_id, ignore_errors=True)
        if self.store:
            self.store.delete(job_id)
        return True

    def _work(self) -> None:
        while True:
            job_id = self.todo.get()
            job = self.get(job_id)
            if not job:
                continue
            self._update(job_id, status="running", started=time.time())
            folder = self.root / job_id
            result = {"status": "failed", "error": "stopped before it finished"}
            try:
                summary = self.run(folder / job["video"], folder, job["start_s"], job["end_s"])
                if self.web_video:
                    to_web_video(folder / "annotated.mp4", folder / "annotated_web.mp4")
                result = {"status": "done", "summary": summary}
            except Exception as e:  # a bad video must not stop the queue
                result = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
            finally:
                # The upload (faces visible) is gone before the job is reported finished.
                if not self.keep_upload:
                    (folder / job["video"]).unlink(missing_ok=True)
                self._update(job_id, finished=time.time(), **result)
                if self.store:
                    try:
                        self.store.save(job_id, folder, skip={job["video"]})
                    except Exception as e:  # results are still here; only the copy failed
                        self._update(job_id, backup_error=f"{type(e).__name__}: {e}")

    def _update(self, job_id: str, **changes) -> None:
        with self.lock:
            self._write(self.get(job_id) | changes)

    def _write(self, job: dict[str, Any]) -> None:
        tmp = self.root / job["id"] / f"job.json.{uuid.uuid4().hex}.tmp"  # never half a file
        tmp.write_text(json.dumps(job, indent=2))
        tmp.replace(self.root / job["id"] / "job.json")


def to_web_video(source: Path, target: Path) -> bool:
    """H.264 copy, which browsers play (OpenCV writes MPEG-4 part 2: they don't). Needs ffmpeg."""
    if not source.exists() or not shutil.which("ffmpeg"):
        return False
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), "-c:v", "libx264"]
    cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    return subprocess.run(cmd).returncode == 0
