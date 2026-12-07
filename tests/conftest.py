"""Shared test helpers."""

import json
import tarfile

import pytest

SAM3_CLASSES = ["person", "backpack", "handbag", "suitcase", "briefcase"]


def _make_sam3_archive(backup, split, clip, n_frames=2):
    """One toy clip as perception/labeling/sam3_labels.save_archive writes it:
    <backup>/<clip>.tar with <split>/<clip>/*.jpg and clips/<clip>.json (labels = class numbers)."""
    work = backup.parent / f"work_{backup.name}"
    frames = []
    for i in range(n_frames):
        name = f"{clip}/{i * 150:05d}.jpg"
        (work / split / name).parent.mkdir(parents=True, exist_ok=True)
        (work / split / name).write_bytes(b"jpg " + name.encode())
        frames.append({"file_name": name, "width": 64, "height": 48})
        frames[-1] |= {"boxes": [[1, 2, 11, 22]], "scores": [0.8]}
        frames[-1]["labels"] = [i % len(SAM3_CLASSES)]
    (work / "clips").mkdir(parents=True, exist_ok=True)
    (work / f"clips/{clip}.json").write_text(json.dumps(frames))
    backup.mkdir(parents=True, exist_ok=True)
    (backup / "config.json").write_text(json.dumps({"classes": SAM3_CLASSES}))
    with tarfile.open(backup / f"{clip}.tar", "w") as tar:
        for part in (f"{split}/{clip}", f"clips/{clip}.json"):
            tar.add(work / part, arcname=part)


@pytest.fixture
def make_sam3_archive():
    return _make_sam3_archive
