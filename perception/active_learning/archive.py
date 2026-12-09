"""Read Ward's SAM 3 labels from their Drive backup, without running SAM 3 (P2).

    from perception.active_learning.archive import extract, unpack
    # Ward's labels on the shared Drive: faceblind-va/data/labels/sam3_pseudo_v4 (584 <clip>.tar
    # for the train, valid and test clips, plus config.json). Only train and valid are read here.
    unpack(f"{DRIVE}/data/labels/sam3_pseudo_v4", "/content/data/labels/sam3_pseudo_v4", "train",
           clips, images=False)                       # labels of every clip, no pictures
    extract(backup, out, "train", picked_frames)      # then only the pictures needed

perception/labeling/sam3_labels.py saves each labeled clip as one archive, <backup>/<clip>.tar,
holding <split>/<clip>/*.jpg and clips/<clip>.json, next to config.json (its classes). Its own
label() would unpack them too, but it starts SAM 3 on any clip that has no archive yet. This only
reads what is there and reports what is missing.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from perception.active_learning.pool import clip_of
from perception.labeling.sam3_labels import to_coco


def config_sha256(backup: str | Path) -> str:
    """SHA-256 of the labels' config.json: which SAM 3 settings (and classes) made them."""
    path = Path(backup) / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"no config.json in {backup}: are Ward's SAM 3 labels there?")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unpack(
    backup: str | Path,
    out: str | Path,
    split: str,
    clips: Iterable[str],
    images: bool | Iterable[str] = True,
) -> dict[str, Any]:
    """Write out/<split>/_annotations.coco.json from the clips' archives (SAM 3's own classes).

    images: True = every picture, False = none, or a list of frames to extract.
    """
    backup, out, clips = Path(backup), Path(out), list(clips)
    found = [c for c in clips if (backup / f"{c}.tar").exists()]
    if not found:
        raise FileNotFoundError(f"no SAM 3 archives (<clip>.tar) for the {split} clips in {backup}")
    classes = json.loads((backup / "config.json").read_text())["classes"]
    frames = []
    for clip in found:
        with tarfile.open(backup / f"{clip}.tar") as tar:
            frames += json.load(tar.extractfile(f"clips/{clip}.json"))
    coco = to_coco(frames, classes)
    (out / split).mkdir(parents=True, exist_ok=True)
    part = out / split / "part_annotations.coco.json"
    part.write_text(json.dumps(coco))
    os.replace(part, out / split / "_annotations.coco.json")
    wanted = [f["file_name"] for f in frames] if images is True else images or []
    n = extract(backup, out, split, wanted)
    missing = [c for c in clips if c not in set(found)]
    summary = {"clips": len(clips), "found": len(found), "missing": missing}
    return summary | {"frames": len(frames), "images": n}


def extract(backup: str | Path, out: str | Path, split: str, frames: Iterable[str]) -> int:
    """Copy these frames' pictures to out/<split>/<clip>/; returns how many were not there yet."""
    by_clip: dict[str, list[str]] = defaultdict(list)
    for f in frames:
        if not (Path(out) / split / f).exists():
            by_clip[clip_of(f)].append(f)
    for clip, names in by_clip.items():
        with tarfile.open(Path(backup) / f"{clip}.tar") as tar:
            for name in names:
                try:
                    source = tar.extractfile(f"{split}/{name}")
                except KeyError:
                    raise FileNotFoundError(f"{split}/{name} is not in {clip}.tar") from None
                target = Path(out) / split / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with open(target.with_name(f"part_{target.name}"), "wb") as f:
                    shutil.copyfileobj(source, f)
                os.replace(target.with_name(f"part_{target.name}"), target)
    return sum(len(n) for n in by_clip.values())
