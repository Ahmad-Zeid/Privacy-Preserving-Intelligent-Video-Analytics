"""Read Ward's SAM 3 labels from their archives, without running SAM 3 (P2).

    from perception.active_learning.archive import extract, local_archives, unpack
    # Ward's labels on the shared Drive: faceblind-va/data/labels/sam3_pseudo_v4 (584 <clip>.tar
    # for the train, valid and test clips, plus config.json). Only train and valid are copied.
    backup = local_archives(cfg, f"{DRIVE}/data", "/content/data")   # Drive -> local disk, once
    unpack(backup, "/content/data/labels/sam3_pseudo_v4", "train", clips, images=False)
    extract(backup, out, "train", picked_frames)      # then only the pictures needed

perception/labeling/sam3_labels.py saves each labeled clip as one archive, <backup>/<clip>.tar,
holding <split>/<clip>/*.jpg and clips/<clip>.json, next to config.json (its classes). Its own
label() would unpack them too, but it starts SAM 3 on any clip that has no archive yet. This only
reads what is there and reports what is missing.

Google Drive's Colab mount drops ("[Errno 103] Software caused connection abort") when a notebook
opens many files in a row. So the archives are first copied to the local disk (`mirror`: one
listing of the Drive folder, one copy per archive, retried) and only that copy is read. Archives
are plain tar: opened once each, never tried as gzip / bz2 / xz first.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import time
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from perception.active_learning.pool import clip_of
from perception.labeling.sam3_labels import REPO, to_coco

REMOUNT = (
    "Run the notebook's remount cell (drive.flush_and_unmount(), then drive.mount(..., "
    "force_remount=True)) and rerun the cell that failed: finished copies are kept."
)


class DriveError(RuntimeError):
    """Google Drive kept failing after every retry."""


def open_tar(path: str | Path) -> tarfile.TarFile:
    """A plain (uncompressed) tar, as sam3_labels.save_archive writes: one open, no guessing."""
    try:
        return tarfile.open(path, "r:")
    except tarfile.ReadError as e:
        raise ValueError(f"{path} is not a plain (uncompressed) tar archive: {e}") from None


def retry(action, what: str, retries: int, wait: float, sleep) -> Any:
    """action(), again after wait, 2 wait, ... seconds when Drive drops; DriveError at the end."""
    for attempt in range(1, retries + 1):
        try:
            return action()
        except OSError as e:
            if attempt == retries:
                raise DriveError(f"Google Drive keeps failing on {what}: {e}. {REMOUNT}") from e
            print(f"{what}: {e}; retrying in {wait * attempt:.0f} s", flush=True)
            sleep(wait * attempt)
    return None


def copy_files(
    src: str | Path,
    dest: str | Path,
    names: Iterable[str],
    refresh: Iterable[str] = (),
    copy=shutil.copyfile,
    retries: int = 5,
    wait: float = 10,
    sleep=time.sleep,
    what: str = "files",
) -> int:
    """Copy src/<name> to dest/<name> (names may have folders); returns how many were copied.

    A file already in dest is skipped, except those in `refresh` (always copied again). Each copy
    is written as <name>.part and renamed when whole, so a half copy never counts as done; when
    Drive drops it is retried after wait, 2 wait, ... seconds; after `retries` failures: DriveError.
    """
    src, dest, again = Path(src), Path(dest), set(refresh)
    todo = [n for n in names if n in again or not (dest / n).exists()]
    if len(todo) > len(again):
        print(f"Copying {len(todo)} {what} from {src} to {dest}", flush=True)
    for i, name in enumerate(todo, 1):
        target = dest / name
        part = target.with_name(f"{target.name}.part")

        def once(name: str = name, target: Path = target, part: Path = part) -> None:
            part.parent.mkdir(parents=True, exist_ok=True)
            part.unlink(missing_ok=True)
            copy(src / name, part)
            os.replace(part, target)

        retry(once, f"copying {name}", retries, wait, sleep)
        if len(todo) > 1 and (i % 50 == 0 or i == len(todo)):
            print(f"  {i} of {len(todo)} copied", flush=True)
    return len(todo)


def mirror(
    backup: str | Path,
    dest: str | Path,
    clips: Iterable[str],
    copy=shutil.copyfile,
    retries: int = 5,
    wait: float = 10,
    sleep=time.sleep,
) -> dict[str, Any]:
    """Copy config.json and these clips' <clip>.tar from `backup` (Drive) to `dest` (local disk).

    An archive already in `dest` is skipped (copies are written as .part and renamed when whole);
    config.json is always copied again (tiny, so its SHA-256 is Drive's). A clip without an archive
    is listed in `missing`. Each Drive step is retried; after `retries` failures: DriveError.
    """
    backup, dest, clips = Path(backup), Path(dest), list(clips)
    dest.mkdir(parents=True, exist_ok=True)
    have = set(retry(lambda: os.listdir(backup), f"listing {backup}", retries, wait, sleep))
    if "config.json" not in have:
        raise FileNotFoundError(f"no config.json in {backup}: are Ward's SAM 3 labels there?")
    opts = {"copy": copy, "retries": retries, "wait": wait, "sleep": sleep}
    copy_files(backup, dest, ["config.json"], refresh=["config.json"], **opts)
    tars = [f"{c}.tar" for c in clips if f"{c}.tar" in have]
    copied = copy_files(backup, dest, tars, what="SAM 3 archives", **opts)
    missing = [c for c in clips if f"{c}.tar" not in have]
    return {"copied": copied, "skipped": len(tars) - copied, "missing": missing}


def local_archives(
    cfg: dict[str, Any], backup_root: str | Path, local: str | Path, **kwargs: Any
) -> Path:
    """The train and valid archives of the config's SAM 3 labels, copied to <local>/archives/."""
    clips = [c for s in ("train", "valid") for c in (REPO / cfg[f"{s}_clips"]).read_text().split()]
    dest = Path(local) / "archives" / cfg["pseudo_labels"]
    got = mirror(Path(backup_root) / cfg["pseudo_labels"], dest, clips, **kwargs)
    print(f"SAM 3 archives on the local disk: {got['copied']} copied now, {got['skipped']} already")
    return dest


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
        with open_tar(backup / f"{clip}.tar") as tar:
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
        with open_tar(Path(backup) / f"{clip}.tar") as tar:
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
