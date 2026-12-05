"""The API's job queue, with a fake pipeline (no models, no web packages)."""

import json
import time
from pathlib import Path

from serving.api.jobs import Jobs


def wait(jobs, job_id, seconds=5):
    end = time.time() + seconds
    while jobs.get(job_id)["status"] in ("queued", "running") and time.time() < end:
        time.sleep(0.02)
    return jobs.get(job_id)


def fake_pipeline(video, out_dir, start_s, end_s):
    if b"broken" in Path(video).read_bytes():
        raise ValueError("cannot read this video")
    (out_dir / "events.jsonl").write_text(json.dumps({"type": "abandoned_object"}) + "\n")
    return {"frames": 10, "start_s": start_s}


def upload(tmp_path, content=b"video"):
    f = tmp_path / "incoming.avi"
    f.write_bytes(content)
    return f


def test_a_job_runs_and_the_original_video_is_deleted(tmp_path):
    jobs = Jobs(tmp_path / "jobs", fake_pipeline, web_video=False)
    job = jobs.create("clip.AVI", upload(tmp_path), start_s=5)
    assert job["status"] == "queued" and job["name"] == "clip.AVI"
    done = wait(jobs, job["id"])
    assert done["status"] == "done" and done["summary"] == {"frames": 10, "start_s": 5}
    assert job["video"] == "clip.avi"
    assert not (tmp_path / "jobs" / job["id"] / "clip.avi").exists()  # faces were visible in it
    assert jobs.file(job["id"], "events.jsonl").read_text().startswith('{"type"')
    assert jobs.file(job["id"], "missing.jsonl") is None


def test_a_bad_video_fails_without_stopping_the_queue(tmp_path):
    jobs = Jobs(tmp_path / "jobs", fake_pipeline, web_video=False)
    bad = jobs.create("bad.mp4", upload(tmp_path, b"broken"))
    good = jobs.create("good.mp4", upload(tmp_path))
    assert wait(jobs, bad["id"])["error"] == "ValueError: cannot read this video"
    assert wait(jobs, good["id"])["status"] == "done"
    assert jobs.file(bad["id"], "events.jsonl") is None
    assert [j["id"] for j in jobs.list()] == [good["id"], bad["id"]]  # newest first


def test_unfinished_jobs_run_again_after_a_restart(tmp_path):
    first = Jobs(tmp_path / "jobs", lambda *a: time.sleep(60), web_video=False)
    job = first.create("clip.mp4", upload(tmp_path))
    again = Jobs(tmp_path / "jobs", fake_pipeline, web_video=False)  # the server restarted
    assert wait(again, job["id"])["status"] == "done"


def test_only_real_job_ids_are_read(tmp_path):
    jobs = Jobs(tmp_path / "jobs", fake_pipeline, web_video=False)
    assert jobs.get("../../etc") is None and jobs.file("../x", "events.jsonl") is None
    job = jobs.create("../../my video (1).mp4", upload(tmp_path))
    assert job["video"] == "my_video_1.mp4" and job["name"] == "my video (1).mp4"
