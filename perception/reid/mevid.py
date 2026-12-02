"""MEVID dataset index: which image files form which tracklet, and whose they are.

Shared by P3 (OSNet) and P4 (DINOv2). Pure Python + numpy; no images are read here.

Expected layout under `root` (Kitware/MEVID README: mevid-v1-annotation-data.zip + the 2 tgz files):

    root/
      bbox_train/<first 4 chars of name>/<name>.jpg
      bbox_test/<first 4 chars of name>/<name>.jpg
      train_name.txt  test_name.txt          one image file name per line
      track_train_info.txt  track_test_info.txt
                                             one tracklet per row:
                                             start end person_id outfit_id camera_id
                                             (start/end are inclusive line numbers in *_name.txt)
      query_IDX.txt                          row numbers of track_test_info.txt that are queries;
                                             every other test tracklet is gallery

Image names look like 0201O003C330T004F00192.jpg: person 0201, outfit 003, camera 330, tracklet 004,
frame 00192. Download: https://mevadata-public-01.s3.amazonaws.com/mevid-annotations/ (MEVA data,
CC BY 4.0, credit Kitware/IARPA).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ANNOTATION_FILES = (
    "train_name.txt",
    "test_name.txt",
    "track_train_info.txt",
    "track_test_info.txt",
    "query_IDX.txt",
)


@dataclass(frozen=True)
class Tracklet:
    img_paths: tuple[Path, ...]
    pid: int  # original MEVID person ID
    outfit: int  # outfit ID, unique only together with pid
    camid: int


@dataclass(frozen=True)
class MevidSplit:
    train: list[Tracklet]
    query: list[Tracklet]
    gallery: list[Tracklet]

    def summary(self) -> dict[str, dict[str, int]]:
        out = {}
        for name in ("train", "query", "gallery"):
            ts = getattr(self, name)
            out[name] = {
                "ids": len({t.pid for t in ts}),
                "outfits": len({(t.pid, t.outfit) for t in ts}),
                "tracklets": len(ts),
                "images": sum(len(t.img_paths) for t in ts),
            }
        return out


def _read_names(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def _read_table(path: Path, ncols: int | None = None) -> np.ndarray:
    # MEVID writes integers in float format (np.savetxt default: "0.000000000000000000e+00"),
    # so read floats and round, as Kitware's own loader does.
    arr = np.rint(np.loadtxt(path, dtype=np.float64, ndmin=2 if ncols else 1)).astype(np.int64)
    if ncols and arr.shape[1] != ncols:
        raise ValueError(f"{path.name}: expected {ncols} columns, got {arr.shape[1]}")
    return arr


def _tracklets(names: list[str], info: np.ndarray, img_dir: Path) -> list[Tracklet]:
    out = []
    for start, end, pid, outfit, camid in info:
        files = names[start : end + 1]
        if not files:
            continue
        paths = tuple(img_dir / f[:4] / f for f in files)
        out.append(Tracklet(paths, int(pid), int(outfit), int(camid)))
    return out


def load_mevid(root: str | Path) -> MevidSplit:
    root = Path(root)
    missing = [f for f in ANNOTATION_FILES if not (root / f).exists()]
    if missing:
        raise FileNotFoundError(f"MEVID annotation files missing under {root}: {missing}")

    test_info = _read_table(root / "track_test_info.txt", 5)
    query_idx = np.unique(_read_table(root / "query_IDX.txt"))
    is_query = np.zeros(len(test_info), dtype=bool)
    is_query[query_idx] = True

    test_names = _read_names(root / "test_name.txt")
    return MevidSplit(
        train=_tracklets(
            _read_names(root / "train_name.txt"),
            _read_table(root / "track_train_info.txt", 5),
            root / "bbox_train",
        ),
        query=_tracklets(test_names, test_info[is_query], root / "bbox_test"),
        gallery=_tracklets(test_names, test_info[~is_query], root / "bbox_test"),
    )


def subsample_frames(n_frames: int, k: int) -> np.ndarray:
    """Indices of k frames spread evenly over a tracklet (all of them if it is shorter)."""
    if n_frames <= k:
        return np.arange(n_frames)
    return np.linspace(0, n_frames - 1, k).round().astype(int)
