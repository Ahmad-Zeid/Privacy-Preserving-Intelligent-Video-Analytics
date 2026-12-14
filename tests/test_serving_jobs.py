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


class FakeStore:
    def __init__(self):
        self.saved, self.deleted = {}, []

    def save(self, job_id, folder, skip):
        self.saved[job_id] = sorted(f.name for f in folder.iterdir() if f.name not in skip)

    def delete(self, job_id):
        self.deleted.append(job_id)

    def restore(self, root):
        return []


def test_finished_jobs_are_copied_and_deleting_removes_both(tmp_path):
    store = FakeStore()
    jobs = Jobs(tmp_path / "jobs", fake_pipeline, web_video=False, store=store)
    job = jobs.create("clip.mp4", upload(tmp_path))
    wait(jobs, job["id"])
    end = time.time() + 5  # the copy is made right after the status turns done: wait for it
    while job["id"] not in store.saved and time.time() < end:
        time.sleep(0.01)
    assert "events.jsonl" in store.saved[job["id"]] and "clip.mp4" not in store.saved[job["id"]]
    assert jobs.delete(job["id"]) and jobs.get(job["id"]) is None
    assert store.deleted == [job["id"]] and not jobs.delete(job["id"])


def test_a_running_job_cannot_be_deleted(tmp_path):
    jobs = Jobs(tmp_path / "jobs", lambda *a: time.sleep(1), web_video=False)
    job = jobs.create("clip.mp4", upload(tmp_path))
    end = time.time() + 2
    while jobs.get(job["id"])["status"] != "running" and time.time() < end:
        time.sleep(0.01)
    assert not jobs.delete(job["id"]) and jobs.get(job["id"])


def test_track_classes_are_small_and_cached(tmp_path):
    import pytest

    pytest.importorskip("fastapi")
    from serving.api.app import track_classes

    tracks = tmp_path / "tracks.jsonl"
    frames = [
        {"tracks": [{"track_id": 7, "cls": "person"}, {"track_id": 3, "cls": "backpack"}]},
        {"tracks": []},
        {"tracks": [{"track_id": 7, "cls": "person"}]},
    ]
    tracks.write_text("\n".join(json.dumps(f) for f in frames) + "\n")
    assert track_classes(tracks) == {"7": "person", "3": "backpack"}
    tracks.write_text("")  # the saved copy is used from now on
    assert track_classes(tracks) == {"7": "person", "3": "backpack"}
