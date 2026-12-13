"""Local copy of a pose folder, verified, so training reads local disk instead of Drive.

`PoseClips` opens every `.npz` of the pose folder once per split, and a study builds the splits
several times: over Drive that took ~2.5 h before the first epoch (2026-12-07). `cache_poses`
copies the folder once and proves the copy is the same data:

1. integrity: each file is hashed (sha256) from the bytes read on the source, written to a temp
   file, re-read from local disk and hashed again, checked as a valid zip, then renamed in place.
   Sizes and hashes go to `<cache>/cache_manifest.json` with the source path and a content
   fingerprint (sha256 over the sorted name:sha list);
2. reuse: a later call re-hashes every cached file against that manifest and re-copies any file that
   is missing, changed, or no longer matches the source's size; files gone from the source go too;
3. dataset: the `sample_id|split|label` key read from inside every cached `.npz` (the same key
   `train.dataset_record` fingerprints) must equal the extraction manifest's rows, so the cache
   holds exactly the extracted windows, no more, no fewer.

It never changes a file's bytes, so training on the cache and on Drive sees identical data.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MANIFEST = "cache_manifest.json"
PATTERNS = ("*.npz", "manifest_*.jsonl")


class CacheError(RuntimeError):
    pass


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _copy(src: Path, dst: Path) -> dict:
    data = src.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(data)
    if _sha(tmp) != sha:
        tmp.unlink(missing_ok=True)
        raise CacheError(f"{src}: local copy differs from the bytes read")
    if dst.suffix == ".npz":
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise CacheError(f"{src}: corrupt npz")
    tmp.replace(dst)
    return {"size": len(data), "sha256": sha}


def sample_key(sample_id: str, split: str, label: str) -> str:
    return f"{sample_id}|{split}|{label}"


def dataset_fingerprint(keys) -> str:
    """Same hash as `train.dataset_record` over `sample_id|split|label` keys."""
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()[:16]


def _npz_key(path: Path) -> str:
    with np.load(path, allow_pickle=False) as z:
        return sample_key(path.stem, str(z["split"]), str(z["label"]))


def cache_poses(src_dir, cache_dir, manifest_name: str, workers: int = 16) -> dict:
    """Copy (or re-verify) `src_dir` into `cache_dir`; returns a summary with fingerprints.
    `manifest_name` is the extraction manifest in `src_dir` (e.g. manifest_train-val.jsonl)."""
    t0 = time.time()
    src, dst = Path(src_dir), Path(cache_dir)
    dst.mkdir(parents=True, exist_ok=True)
    names = sorted({p.name for pat in PATTERNS for p in src.glob(pat)})
    if manifest_name not in names:
        raise CacheError(f"{src / manifest_name} not found")
    sizes = {n: (src / n).stat().st_size for n in names}

    old = {}
    mpath = dst / MANIFEST
    if mpath.exists():
        m = json.loads(mpath.read_text())
        if m.get("source") == str(src):
            old = m["files"]

    def verify(n):  # cached file still identical to what was copied, and to the source size
        e, p = old.get(n), dst / n
        return e is not None and e["size"] == sizes[n] and p.exists() and _sha(p) == e["sha256"]

    with ThreadPoolExecutor(workers) as ex:
        ok = dict(zip(names, ex.map(verify, names), strict=True))
        todo = [n for n in names if not ok[n]]
        copied = dict(zip(todo, ex.map(lambda n: _copy(src / n, dst / n), todo), strict=True))
    files = {n: (copied[n] if n in copied else old[n]) for n in names}
    for p in dst.iterdir():  # files no longer in the source, and leftovers of killed copies
        if p.name != MANIFEST and (p.name not in files or p.suffix == ".part"):
            p.unlink() if p.is_file() else shutil.rmtree(p)

    content = hashlib.sha256(
        "\n".join(f"{n}:{files[n]['sha256']}" for n in names).encode()
    ).hexdigest()[:16]
    rows = [json.loads(x) for x in (dst / manifest_name).read_text().splitlines() if x.strip()]
    want = {sample_key(r["sample_id"], r["split"], r["label"]) for r in rows}
    with ThreadPoolExecutor(workers) as ex:
        have = set(ex.map(_npz_key, sorted(dst.glob("*.npz"))))
    if have != want:
        raise CacheError(
            f"cached poses do not match {manifest_name}: {len(want - have)} missing, "
            f"{len(have - want)} extra or relabelled (e.g. {sorted(want ^ have)[:3]})"
        )
    summary = {
        "source": str(src),
        "cache": str(dst),
        "n_files": len(names),
        "copied": len(copied),
        "reused": len(names) - len(copied),
        "content_fingerprint": content,
        "dataset_fingerprint": dataset_fingerprint(have),
        "manifest": manifest_name,
        "seconds": round(time.time() - t0, 1),
    }
    tmp = mpath.with_name(MANIFEST + ".tmp")
    tmp.write_text(json.dumps({**summary, "files": files}))
    os.replace(tmp, mpath)
    return summary
