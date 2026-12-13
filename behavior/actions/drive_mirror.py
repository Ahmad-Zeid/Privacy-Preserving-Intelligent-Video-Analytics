"""Drive without a Drive mount: run the P1 notebooks on Kaggle (configs/actions/kaggle.yaml).

On Colab, DATA_ROOT is the mounted Drive folder `faceblind-va/data`. Kaggle has no Drive mount, so
DATA_ROOT there is a local mirror of that folder kept with rclone:

- `pull(rel)` copies one Drive file or folder to the mirror before a sequence runs (only what the
  sequence reads; a missing path is fine). rclone checks every transfer's hash;
- `autosync(rels)` pushes the sequence's outputs back every `every_s` while it runs, and once more
  when it ends (also on failure), so a killed session loses at most one interval;
- only `rclone copy` / `copyto` are used: nothing on Drive is deleted, and `never_push` folders
  (read-only inputs, superseded results) are refused;
- `packed` folders (tens of thousands of small pose files) travel as tar shards under
  `packs/<folder>/` on Drive instead of one file at a time: Drive accepts only a few new files per
  second, so 22k loose files took ~4 h to upload (run 20261210-000359) and a shard of 2,000 takes
  seconds. Each shard carries a sha256 per file; `unpack` checks every file against it (and every
  .npz as a zip) before it is placed. `pack_new` packs only files not yet packed with the same
  sha256, newest first, so freshly extracted poses go up before reusable copies. A folder with no
  packs on Drive is pulled file by file once (`loose: pull`) and packed for the next run, or left
  to the run to rebuild (`loose: ignore`). The loose folder on Drive itself is never written;
- each pushed path syncs in its own thread, so status and gate files never wait behind poses.

The notebooks are unchanged apart from reading DATA_ROOT, the repo folder and the pose cache from
the environment when the driver launches them. Fingerprints, gates, locks and resumability are the
notebooks' own: their state files live under DATA_ROOT and travel with the mirror.

Credentials come from Kaggle Secrets (or the environment), are never printed, and the rclone config
is written with mode 600 outside /kaggle/working, so nothing reaches the notebook's saved output.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path

import yaml

RCLONE_SOURCES = (  # same release files; the second is GitHub's copy of the release
    "https://downloads.rclone.org/{v}",
    "https://github.com/rclone/rclone/releases/download/{v}",
)
MISSING_CODES = (3, 4)  # rclone: directory not found, file not found
PACKS = "packs"  # packs/<folder>/<shard>.tar on Drive and in the mirror
INDEX = "_index.json"  # last member of every shard: {name: {"sha256", "size"}}
SYNC_FORMAT = 2  # 2 = packed pose folders, one sync thread per path (the drivers check this)


# ------------------------------------------------------------------ config and environment


def load_config(path: str | Path = "configs/actions/kaggle.yaml") -> dict:
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    check_config(cfg)
    return cfg


def _rel_ok(rel: str) -> bool:
    return bool(rel) and not rel.startswith("/") and ".." not in Path(rel).parts


def _under(rel: str, root: str) -> bool:
    return rel == root or rel.startswith(root.rstrip("/") + "/")


def check_config(cfg: dict) -> None:
    """Every staged path is relative to DATA_ROOT; nothing pushed is (inside) a read-only folder."""
    problems = []
    for name, s in cfg["sequences"].items():
        for rel in s.get("pull", []) + s.get("push", []):
            if not _rel_ok(rel):
                problems.append(f"{name}: {rel!r} is not a relative path inside DATA_ROOT")
        for rel in s.get("push", []):
            for ro in cfg.get("never_push", []):
                if _under(rel, ro) or _under(ro, rel):
                    problems.append(f"{name}: pushes {rel}, which overlaps read-only {ro}")
    for rel, opt in (cfg.get("packed") or {}).items():
        if not _rel_ok(rel) or (opt or {}).get("loose", "pull") not in ("pull", "ignore"):
            problems.append(f"packed {rel!r}: a relative folder with loose: pull | ignore")
        for ro in cfg.get("never_push", []):
            if _under(packs_rel(rel), ro) or _under(ro, packs_rel(rel)):
                problems.append(f"packs of {rel} would be written inside read-only {ro}")
    if problems:
        raise ValueError("; ".join(problems))


def runtime() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") is not None:
        return "colab"
    return "local"


def secret(name: str, required: bool = True) -> str | None:
    """Environment, then Kaggle Secrets, then Colab Secrets. The value is never printed."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret(name)
    except Exception:
        pass
    try:
        from google.colab import userdata

        return userdata.get(name)
    except Exception:
        pass
    if required:
        raise KeyError(
            f"secret {name} not found: add it in Kaggle (Add-ons > Secrets) and attach it"
        )
    return None


# ------------------------------------------------------------------ rclone


def _download(url: str) -> bytes:
    """urllib with a curl-like User-Agent (downloads.rclone.org answers 403 to Python's default),
    then the curl binary if present."""
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0", "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()
    except Exception as first:
        if not shutil.which("curl"):
            raise
        p = subprocess.run(["curl", "-fsSL", "--retry", "3", url], capture_output=True)
        if p.returncode:
            raise RuntimeError(f"{url}: urllib {first}; curl exit {p.returncode}") from first
        return p.stdout


def _install_zip(base: str, version: str, dest: Path, fetch) -> None:
    """One release zip from `base`, checked against the SHA256SUMS published with it."""
    name = f"rclone-{version}-linux-amd64"
    sums = fetch(f"{base}/SHA256SUMS").decode()
    want = next((ln.split()[0] for ln in sums.splitlines() if ln.endswith(f"{name}.zip")), None)
    if want is None:
        raise RuntimeError(f"{name}.zip not listed in {base}/SHA256SUMS")
    blob = fetch(f"{base}/{name}.zip")
    if hashlib.sha256(blob).hexdigest() != want:
        raise RuntimeError(f"{name}.zip from {base} does not match its SHA256SUMS entry")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        dest.write_bytes(z.read(f"{name}/rclone"))
    dest.chmod(0o755)


def _install_apt(run=subprocess.run) -> Path:
    """Ubuntu's rclone package (signed by the distribution; older than the pinned release)."""
    sudo = [] if not hasattr(os, "geteuid") or os.geteuid() == 0 else ["sudo", "-n"]
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    for cmd in (["apt-get", "update", "-qq"], ["apt-get", "install", "-y", "-qq", "rclone"]):
        p = run(sudo + cmd, capture_output=True, text=True, env=env)
        if p.returncode:
            raise RuntimeError(f"{' '.join(cmd)}: {p.stderr.strip()[-300:]}")
    found = shutil.which("rclone")
    if not found:
        raise RuntimeError("apt-get installed rclone but it is not on PATH")
    return Path(found)


def install_rclone(
    version: str, dest_dir: str | Path, fetch=_download, apt: bool = True, run=subprocess.run
) -> Path:
    """rclone, from the first source that works:
    1. already installed in `dest_dir` or on PATH;
    2. the official `version` zip from downloads.rclone.org, then the same zip from the GitHub
       release; each checked against the SHA256SUMS published with that release;
    3. apt-get (Ubuntu package). Raises with every source's error if none works."""
    dest = Path(dest_dir) / "rclone"
    if dest.exists():
        return dest
    found = shutil.which("rclone")
    if found:
        return Path(found)
    errors = []
    for base in RCLONE_SOURCES:
        try:
            _install_zip(base.format(v=version), version, dest, fetch)
            return dest
        except Exception as e:
            errors.append(f"{base.format(v=version)}: {e}"[:300])
    if apt:
        try:
            return _install_apt(run)
        except Exception as e:
            errors.append(f"apt-get: {e}"[:300])
    raise RuntimeError("could not install rclone; " + " | ".join(errors))


def rclone_version(rclone: str | Path) -> str:
    p = subprocess.run([str(rclone), "version"], capture_output=True, text=True)
    return p.stdout.splitlines()[0] if p.stdout else p.stderr.strip()[-200:]


def write_rclone_conf(
    path: str | Path,
    remote: str,
    folder_id: str,
    token: str,
    client_id: str | None = None,
    client_secret: str | None = None,
) -> Path:
    """rclone config for one Drive folder (root_folder_id), readable by the owner only."""
    tok = json.loads(token)
    if not tok.get("refresh_token"):
        raise ValueError(
            "the Drive token has no refresh_token: paste the whole JSON printed by "
            "`rclone authorize drive`"
        )
    lines = [
        f"[{remote}]",
        "type = drive",
        "scope = drive",
        f"root_folder_id = {folder_id.strip()}",
    ]
    if client_id and client_secret:
        lines += [f"client_id = {client_id.strip()}", f"client_secret = {client_secret.strip()}"]
    lines.append(f"token = {json.dumps(tok)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ------------------------------------------------------------------ packs (tar shards)


class PackError(RuntimeError):
    pass


def packs_rel(rel: str) -> str:
    return f"{PACKS}/{rel}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _npz_ok(data: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return z.testzip() is None
    except (zipfile.BadZipFile, OSError, EOFError):
        return False


def _in_progress(name: str) -> bool:  # temp files of cache_poses, migrate and rclone
    return name.endswith((".part", ".tmp")) or ".tmp." in name


def shard_index(shard: str | Path) -> dict:
    with tarfile.open(shard) as t:
        return json.load(t.extractfile(t.getmember(INDEX)))


def packed_files(packs_dir: str | Path) -> dict[str, tuple[Path, str]]:
    """name -> (shard, sha256) of its latest packed version (shards in name order, later wins)."""
    out = {}
    for shard in sorted(Path(packs_dir).glob("*.tar")):
        out.update({n: (shard, e["sha256"]) for n, e in shard_index(shard).items()})
    return out


def pack_new(
    src_dir: str | Path,
    packs_dir: str | Path,
    max_files: int = 2000,
    max_bytes: int = 256 << 20,
    settle_s: float = 10,
    seen: dict | None = None,
) -> list[dict]:
    """New shards in `packs_dir` holding every file under `src_dir` that is not packed yet with the
    same sha256, newest first. Skipped until a later call: temp files, files modified in the last
    `settle_s` seconds, and .npz files that are not a complete zip (still being written).
    `seen` (name -> (size, mtime_ns, sha256)) spares re-hashing unchanged files between calls."""
    src, packs = Path(src_dir), Path(packs_dir)
    packs.mkdir(parents=True, exist_ok=True)
    have = {n: sha for n, (_, sha) in packed_files(packs).items()}
    seen = {} if seen is None else seen
    now, new = time.time(), []
    for p in src.rglob("*"):
        name = p.relative_to(src).as_posix()
        if not p.is_file() or _in_progress(p.name):
            continue
        st = p.stat()
        if now - st.st_mtime < settle_s:
            continue
        key = (st.st_size, st.st_mtime_ns)
        if seen.get(name, (None, None, None))[:2] != key:
            seen[name] = (*key, _sha256(p))
        if have.get(name) != seen[name][2]:
            if p.suffix == ".npz" and not _npz_ok(p.read_bytes()):
                seen.pop(name)  # still being written: next call
                continue
            new.append((st.st_mtime, name, p, seen[name][2]))
    new.sort(key=lambda x: (-x[0], x[1]))
    groups, size = [], 0  # at most max_files files and about max_bytes per shard
    for item in new:
        if not groups or len(groups[-1]) >= max_files or size >= max_bytes:
            groups.append([])
            size = 0
        groups[-1].append(item)
        size += item[2].stat().st_size
    stamp, shards, seq = time.strftime("%Y%m%d-%H%M%S"), [], 0
    for group in groups:
        while (packs / f"{stamp}-{seq:04d}.tar").exists():
            seq += 1
        dst = packs / f"{stamp}-{seq:04d}.tar"
        tmp, index = dst.with_name(dst.name + ".part"), {}
        with tarfile.open(tmp, "w") as t:
            for mtime, name, p, sha in group:
                data = p.read_bytes()
                bad_npz = p.suffix == ".npz" and not _npz_ok(data)
                if hashlib.sha256(data).hexdigest() != sha or bad_npz:
                    seen.pop(name, None)  # changed while packing: next call
                    continue
                info = tarfile.TarInfo(name)
                info.size, info.mtime = len(data), int(mtime)
                t.addfile(info, io.BytesIO(data))
                index[name] = {"sha256": sha, "size": len(data)}
            blob = json.dumps(index).encode()
            info = tarfile.TarInfo(INDEX)
            info.size = len(blob)
            t.addfile(info, io.BytesIO(blob))
        if not index:
            tmp.unlink()
            continue
        tmp.replace(dst)
        shards.append({"shard": dst.name, "files": len(index)})
    return shards


def unpack(packs_dir: str | Path, dst_dir: str | Path) -> dict:
    """Every packed file into `dst_dir` (latest version of each name). Each file's sha256 must equal
    its shard's index and each .npz must be a valid zip, or nothing more is written (PackError).
    A file already in `dst_dir` with the expected sha256 is kept as is."""
    dst_dir = Path(dst_dir)
    latest = packed_files(packs_dir)
    by_shard: dict[Path, list[str]] = {}
    for name, (shard, _) in latest.items():
        by_shard.setdefault(shard, []).append(name)
    written = kept = 0
    for shard, names in sorted(by_shard.items()):
        with tarfile.open(shard) as t:
            for name in names:
                if name.startswith("/") or ".." in Path(name).parts or name == INDEX:
                    raise PackError(f"{shard.name}: unsafe member {name!r}")
                sha, dst = latest[name][1], dst_dir / name
                if dst.exists() and _sha256(dst) == sha:
                    kept += 1
                    continue
                data = t.extractfile(name).read()
                if hashlib.sha256(data).hexdigest() != sha:
                    raise PackError(f"{shard.name}: {name} does not match its sha256")
                if dst.suffix == ".npz" and not _npz_ok(data):
                    raise PackError(f"{shard.name}: {name} is not a valid npz")
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".part")
                tmp.write_bytes(data)
                tmp.replace(dst)
                written += 1
    return {"files": len(latest), "written": written, "kept": kept, "shards": len(by_shard)}


# ------------------------------------------------------------------ Drive folders by id


FOLDER = "application/vnd.google-apps.folder"
DRIVE_API = "https://www.googleapis.com/drive/v3/files"


def _rfc3339_seconds(s: str | None) -> float | None:
    """Epoch seconds of rclone's token expiry (Go RFC 3339, nanoseconds), or None."""
    if not s:
        return None
    import datetime as dt
    import re

    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?(Z|[+-]\d\d:\d\d)$", s.strip())
    if not m:
        return None
    tz = "+00:00" if m.group(3) == "Z" else m.group(3)
    return dt.datetime.fromisoformat(m.group(1) + tz).timestamp() + float(m.group(2) or 0)


class DriveAPI:
    """The few Drive calls rclone cannot do by id: list a folder's children, move a file between
    folders, rename. Drive allows two folders with the same name (two sync threads both created
    `packs` on 2026-12-10); rclone then resolves a path to either one. The access token is the one
    rclone keeps in its config (refreshed by an rclone call first); it is never printed.

    An access token lives about an hour, and a sequence's pulls can take longer: the token is
    refreshed again when it is about to expire, and once after a 401. Until 2026-12-14 the first
    token was kept for the whole session, so a later folder check failed with 401 (reproduced:
    the check of `packs/poses/rtmpose-m-v2-test` after a 6-min val pull). Rate limits (403/429 with
    a rate reason) and server errors are retried with backoff, as rclone does for its own calls."""

    REFRESH_BEFORE_S = 120  # refresh a token that expires within this many seconds
    RETRIES = 5
    RATE_REASONS = ("rateLimitExceeded", "userRateLimitExceeded", "backendError")

    def __init__(self, rclone, conf, remote, runner=subprocess.run, opener=urllib.request.urlopen,
                 sleep=time.sleep, now=time.time):  # fmt: skip
        self.rclone, self.conf, self.remote = str(rclone), Path(conf), remote
        self.runner, self.opener, self.sleep, self.now = runner, opener, sleep, now
        self._token: dict | None = None

    def _read_token(self) -> dict | None:
        for line in self.conf.read_text().splitlines():
            if line.startswith("token = "):
                return json.loads(line[len("token = ") :])
        return None

    def _expires_soon(self, tok: dict) -> bool:
        exp = _rfc3339_seconds(tok.get("expiry"))
        return exp is not None and exp - self.now() < self.REFRESH_BEFORE_S

    def _access_token(self, refresh: bool = False) -> str:
        if refresh or self._token is None or self._expires_soon(self._token):
            # any rclone call refreshes an expired token and saves it in the config
            cmd = [self.rclone, "--config", str(self.conf), "lsf", "--dirs-only", f"{self.remote}:"]
            self.runner(cmd, capture_output=True, text=True)
            self._token = self._read_token()
        if not self._token or not self._token.get("access_token"):
            raise RuntimeError(f"no Drive token in {self.conf}")
        return self._token["access_token"]

    def _retryable(self, e: urllib.error.HTTPError) -> bool:
        if e.code == 429 or 500 <= e.code < 600:
            return True
        if e.code != 403:
            return False
        try:
            err = json.loads(e.read() or b"{}").get("error", {})
        except ValueError:
            return False
        return any(x.get("reason") in self.RATE_REASONS for x in err.get("errors", []))

    def _call(self, url: str, method: str = "GET", body: dict | None = None) -> dict:
        refresh = False
        for attempt in range(self.RETRIES + 1):
            req = urllib.request.Request(
                url, method=method, data=json.dumps(body).encode() if body else None
            )
            req.add_header("Authorization", f"Bearer {self._access_token(refresh)}")
            if body:
                req.add_header("Content-Type", "application/json")
            try:
                with self.opener(req, timeout=60) as r:
                    return json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as e:
                last = attempt == self.RETRIES
                if e.code == 401 and not refresh and not last:  # expired or revoked: refresh once
                    refresh = True
                    continue
                if last or not self._retryable(e):
                    raise
                refresh = False
                self.sleep(min(60, 2**attempt))
        raise AssertionError("unreachable")

    def children(self, folder_id: str) -> list[dict]:
        q = urllib.parse.quote(f"'{folder_id}' in parents and trashed = false")
        out, page = [], ""
        while True:
            fields = "nextPageToken,files(id,name,mimeType,md5Checksum,size)"
            r = self._call(f"{DRIVE_API}?q={q}&fields={fields}&pageSize=1000&pageToken={page}")
            out += r.get("files", [])
            page = r.get("nextPageToken")
            if not page:
                return out

    def move(self, file_id: str, old_parent: str, new_parent: str) -> None:
        self._call(f"{DRIVE_API}/{file_id}?addParents={new_parent}&removeParents={old_parent}"
                   "&fields=id", method="PATCH", body={})  # fmt: skip

    def rename(self, file_id: str, name: str) -> None:
        self._call(f"{DRIVE_API}/{file_id}?fields=id", method="PATCH", body={"name": name})


def _folders(api, parent_id: str, name: str) -> list[dict]:
    return [c for c in api.children(parent_id) if c["name"] == name and c["mimeType"] == FOLDER]


def find_unique(api, root_id: str, rel: str) -> str | None:
    """Id of the folder `rel` under `root_id`, or None if absent. Raises if any folder on the way
    exists twice: then a path means two different places (run reconcile_duplicates)."""
    cur = root_id
    for i, part in enumerate(rel.split("/")):
        hits = _folders(api, cur, part)
        if len(hits) > 1:
            where = "/".join(rel.split("/")[: i + 1])
            raise RuntimeError(f"Drive has {len(hits)} folders {where!r} "
                               f"({[h['id'] for h in hits]}): reconcile them first")  # fmt: skip
        if not hits:
            return None
        cur = hits[0]["id"]
    return cur


def _tree(api, folder_id: str, prefix: str = "") -> dict[str, dict]:
    """path -> file entry for every file under `folder_id`."""
    out = {}
    for c in api.children(folder_id):
        path = f"{prefix}{c['name']}"
        if c["mimeType"] == FOLDER:
            out.update(_tree(api, c["id"], path + "/"))
        else:
            out[path] = c
    return out


def reconcile_duplicates(api, root_id: str, name: str = "packs", stamp: str | None = None) -> dict:
    """Merge every same-named folder `name` under `root_id` into one, by id; nothing is deleted.

    The keeper is the folder with the most files. Each file of another copy is moved (Drive keeps
    its id and bytes) into the same sub-path of the keeper, unless the keeper already has that
    path: then both must have the same md5 and size (a verified duplicate, left where it is), or
    nothing is moved at all (conflict). Afterwards every file of every copy must be in the keeper
    with its md5, and the emptied copies are renamed `<name>-duplicate-<stamp>`."""
    copies = _folders(api, root_id, name)
    if len(copies) < 2:
        return {"name": name, "copies": len(copies), "moved": 0, "state": "unique"}
    trees = {c["id"]: _tree(api, c["id"]) for c in copies}
    keep = max(copies, key=lambda c: (len(trees[c["id"]]), c["id"]))["id"]
    plan, dupes, conflicts = [], [], []
    for cid, tree in trees.items():
        if cid == keep:
            continue
        for path, f in sorted(tree.items()):
            k = trees[keep].get(path)
            if k is None:
                plan.append((cid, path, f))
            elif (k.get("md5Checksum"), k.get("size")) == (f.get("md5Checksum"), f.get("size")):
                dupes.append(path)
            else:
                conflicts.append(path)
    if conflicts:
        raise RuntimeError(f"{name}: same path, different content, nothing moved: {conflicts[:5]}")

    def merge(src: str, dst: str) -> None:  # every child of src into dst, by id
        have = {(c["name"], c["mimeType"] == FOLDER): c for c in api.children(dst)}
        for c in api.children(src):
            d = have.get((c["name"], c["mimeType"] == FOLDER))
            if d is None:
                api.move(c["id"], src, dst)  # a folder moves with everything in it
            elif c["mimeType"] == FOLDER:
                merge(c["id"], d["id"])  # files here are verified duplicates (checked above)

    for c in copies:
        if c["id"] != keep:
            merge(c["id"], keep)
    merged = _tree(api, keep)
    missing = [p for t in trees.values() for p, f in t.items()
               if merged.get(p, {}).get("md5Checksum") != f.get("md5Checksum")]  # fmt: skip
    if missing:
        raise RuntimeError(f"{name}: after the merge {len(missing)} files are not in the keeper "
                           f"with their md5 (e.g. {missing[:3]}); nothing renamed")  # fmt: skip
    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    for c in copies:
        if c["id"] != keep:
            api.rename(c["id"], f"{name}-duplicate-{stamp}")
    return {
        "name": name,
        "copies": len(copies),
        "keeper": keep,
        "moved": len(plan),
        "verified_duplicates_left": len(dupes),
        "files": len(merged),
        "state": "merged",
    }


class DriveMirror:
    """Local mirror of the Drive data folder. `runner` is subprocess.run (replaced in tests)."""

    def __init__(
        self,
        rclone,
        conf,
        remote,
        local_root,
        flags=(),
        never_push=(),
        runner=subprocess.run,
        packed=None,
        api=None,
        root_id=None,
    ):
        self.rclone, self.conf, self.remote = str(rclone), str(conf), remote
        self.root = Path(local_root)
        self.flags, self.never_push, self.runner = list(flags), tuple(never_push), runner
        self.packed = {k: (v or {}) for k, v in (packed or {}).items()}
        self.seeded: list[str] = []  # packed folders pulled loose: their new packs go to Drive
        self.api, self.root_id = api, root_id  # DriveAPI: folders checked by id (no duplicates)
        self._seen: dict[str, dict] = {}

    def _rc(self, *args: str, extra: bool = True) -> subprocess.CompletedProcess:
        cmd = [self.rclone, "--config", self.conf, *args, *(self.flags if extra else [])]
        return self.runner(cmd, capture_output=True, text=True)

    def _r(self, rel: str) -> str:
        return f"{self.remote}:{rel}"

    def kind(self, rel: str) -> str | None:
        """'dir', 'file' or None (absent on Drive)."""
        p = self._rc("lsjson", "--stat", self._r(rel), extra=False)
        if p.returncode and "unknown flag" in p.stderr:  # rclone < 1.55 (e.g. Ubuntu's package)
            return self._kind_from_parent(rel)
        if p.returncode in MISSING_CODES or (p.returncode and "not found" in p.stderr.lower()):
            return None
        if p.returncode:
            raise RuntimeError(f"rclone lsjson {rel}: {p.stderr.strip()[-500:]}")
        return "dir" if json.loads(p.stdout)["IsDir"] else "file"

    def _kind_from_parent(self, rel: str) -> str | None:
        parent, name = rel.rsplit("/", 1) if "/" in rel else ("", rel)
        p = self._rc("lsjson", self._r(parent), extra=False)
        if p.returncode in MISSING_CODES or (p.returncode and "not found" in p.stderr.lower()):
            return None
        if p.returncode:
            raise RuntimeError(f"rclone lsjson {parent or '/'}: {p.stderr.strip()[-500:]}")
        hit = next((e for e in json.loads(p.stdout) if e["Name"] == name), None)
        return None if hit is None else ("dir" if hit["IsDir"] else "file")

    def size(self, rel: str) -> dict:
        p = self._rc("size", "--json", self._r(rel), extra=False)
        if p.returncode:
            raise RuntimeError(f"rclone size {rel}: {p.stderr.strip()[-500:]}")
        s = json.loads(p.stdout)
        return {"files": s["count"], "gb": round(s["bytes"] / 1e9, 3)}

    def pull(self, rel: str, files: list[str] | None = None, required: bool = False) -> dict:
        """Drive -> mirror. `files` (names relative to `rel`) restricts a folder pull. A packed
        folder is rebuilt from its packs (all of them; `files` is ignored); with `required`, a
        packed folder without packs on Drive raises instead of being pulled file by file."""
        if rel in self.packed:
            return self._pull_packed(rel, required)
        return self._pull(rel, files)

    def unique(self, rel: str) -> None:
        """Raise if any folder on the path `rel` exists twice on Drive (needs `api`)."""
        if self.api is not None:
            find_unique(self.api, self.root_id, rel)

    def _pull_packed(self, rel: str, required: bool = False) -> dict:
        t0, prel = time.time(), packs_rel(rel)
        self.unique(prel)
        if self.kind(prel) == "dir":
            self._pull(prel)
            out = unpack(self.root / prel, self.root / rel)
            return {"path": rel, "state": "unpacked", **out,
                    "minutes": round((time.time() - t0) / 60, 1)}  # fmt: skip
        if required:
            raise RuntimeError(f"no packs of {rel} on Drive ({prel}): this sequence needs them; "
                               "it does not fall back to pulling single files")  # fmt: skip
        if self.packed[rel].get("loose", "pull") == "ignore":
            return {"path": rel, "state": "no packs on Drive (loose files there are not used)"}
        out = self._pull(rel)
        if out["state"] == "pulled":  # once: packed here, pushed by autosync(packs=seeded)
            shards = pack_new(self.root / rel, self.root / prel, settle_s=0,
                              seen=self._seen.setdefault(rel, {}))  # fmt: skip
            self.seeded.append(rel)
            out["packed_now"] = sum(s["files"] for s in shards)
        return out

    def _pull(self, rel: str, files: list[str] | None = None) -> dict:
        t0, k = time.time(), self.kind(rel)
        local = self.root / rel
        if k is None:
            return {"path": rel, "state": "absent on Drive"}
        if k == "file":
            local.parent.mkdir(parents=True, exist_ok=True)
            p = self._rc("copyto", self._r(rel), str(local))
        else:
            local.mkdir(parents=True, exist_ok=True)
            args = ["copy", self._r(rel), str(local)]
            if files is not None:
                lst = self.root.parent / f"files-from-{abs(hash(rel))}.txt"
                lst.write_text("".join(f + "\n" for f in files))
                args += ["--files-from", str(lst)]
            p = self._rc(*args)
        if p.returncode:
            raise RuntimeError(f"pull {rel} failed: {p.stderr.strip()[-1500:]}")
        n = 1 if k == "file" else sum(1 for x in local.rglob("*") if x.is_file())
        return {
            "path": rel,
            "state": "pulled",
            "local_files": n,
            "minutes": round((time.time() - t0) / 60, 1),
        }

    def push(self, rel: str) -> dict:
        """Mirror -> Drive (copy: adds or updates, never deletes)."""
        if any(_under(rel, ro) or _under(ro, rel) for ro in self.never_push):
            raise PermissionError(f"{rel} is read-only on Drive (never_push)")
        if rel in self.packed:
            return self.push_packs(rel)
        local = self.root / rel
        if not local.exists():
            return {"path": rel, "state": "nothing local"}
        verb = "copy" if local.is_dir() else "copyto"
        # rclone refuses filters on a single file; a folder push skips partly written files
        filt = ["--exclude", "*.part"] if local.is_dir() else []
        p = self._rc(verb, str(local), self._r(rel), *filt)
        if p.returncode:
            raise RuntimeError(f"push {rel} failed: {p.stderr.strip()[-1500:]}")
        return {"path": rel, "state": "pushed"}

    def push_packs(self, rel: str) -> dict:
        """Pack what is new in the packed folder `rel` and upload the new shards, newest first,
        then copy the packs folder (shards an earlier failed round left). Only `packs/<rel>` is
        written on Drive, never `rel` itself."""
        if rel not in self.packed:
            raise ValueError(f"{rel} is not a packed folder")
        local, prel = self.root / rel, packs_rel(rel)
        if not local.exists():
            return {"path": rel, "state": "nothing local"}
        shards = pack_new(local, self.root / prel, seen=self._seen.setdefault(rel, {}))
        for sh in shards:  # newest files are in the first shard
            shard = f"{prel}/{sh['shard']}"
            p = self._rc("copyto", str(self.root / shard), self._r(shard))
            if p.returncode:
                raise RuntimeError(f"push {shard} failed: {p.stderr.strip()[-1500:]}")
        p = self._rc("copy", str(self.root / prel), self._r(prel), "--exclude", "*.part")
        if p.returncode:
            raise RuntimeError(f"push {prel} failed: {p.stderr.strip()[-1500:]}")
        return {"path": rel, "state": "pushed packs", "new_files": sum(s["files"] for s in shards),
                "new_shards": len(shards)}  # fmt: skip

    def make_dirs(self, rels: list[str]) -> None:
        """Create the Drive folders the sync threads write to, one after another, before they start:
        two threads creating the same new folder at once gave Drive two `packs` folders."""
        for rel in rels:
            if (self.root / rel).is_file():
                rel = rel.rsplit("/", 1)[0] if "/" in rel else ""
            if rel:
                p = self._rc("mkdir", self._r(rel), extra=False)
                if p.returncode:
                    raise RuntimeError(f"rclone mkdir {rel}: {p.stderr.strip()[-500:]}")
                self.unique(rel)

    def md5(self, rel: str) -> str:
        p = self._rc("md5sum", self._r(rel), extra=False)
        if p.returncode:
            raise RuntimeError(f"rclone md5sum {rel}: {p.stderr.strip()[-500:]}")
        return p.stdout.split()[0]

    @contextmanager
    def autosync(self, rels: list[str], every_s: float, retry_s: float = 10, packs=()):
        """Push each of `rels` (and the packs of each folder in `packs`) every `every_s`, each path
        in its own thread so a slow one (poses) never delays another (status, gate), while the
        body runs; then a final push of everything with retries. The final push runs also when
        the body raises; its failure is raised loudly."""
        jobs = [(r, self.push) for r in rels] + [(r, self.push_packs) for r in packs]
        self.make_dirs([packs_rel(r) if r in self.packed else r for r in rels]
                       + [packs_rel(r) for r in packs])  # fmt: skip
        state = {"pushes": 0, "errors": [], "last_ok": {}}
        stop, lock = threading.Event(), threading.Lock()

        def loop(rel, fn):
            while not stop.wait(every_s):
                try:
                    fn(rel)
                    with lock:
                        state["pushes"] += 1
                        state["last_ok"][rel] = time.strftime("%H:%M:%S")
                except Exception as e:  # keep going: the next round or the final push retries
                    with lock:
                        state["errors"].append(f"{time.strftime('%H:%M:%S')} {rel}: {e}"[:500])

        threads = [threading.Thread(target=loop, args=j, daemon=True) for j in jobs]
        for th in threads:
            th.start()
        try:
            yield state
        finally:
            stop.set()
            for th in threads:
                th.join()
            last = None
            for attempt in range(3):
                try:
                    for rel, fn in jobs:
                        fn(rel)
                    state["final"] = "ok"
                    break
                except Exception as e:
                    last = e
                    time.sleep(retry_s * (attempt + 1))
            else:
                state["final"] = f"FAILED: {last}"
                raise RuntimeError(
                    f"final push to Drive failed, outputs only on this machine: {last}"
                )


# ------------------------------------------------------------------ resources


def resources(paths: list[str | Path]) -> dict:
    out = {
        "runtime": runtime(),
        "run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
        "cpus": os.cpu_count(),
    }
    out["disk_free_gb"] = {}
    for key in paths:
        p = Path(key)
        q = p if p.exists() else next((a for a in p.parents if a.exists()), Path("/"))
        out["disk_free_gb"][str(key)] = round(shutil.disk_usage(q).free / 1e9, 1)
    try:
        mem = dict(ln.split(":", 1) for ln in Path("/proc/meminfo").read_text().splitlines())
        out["ram_gb"] = round(int(mem["MemTotal"].split()[0]) / 1e6, 1)
        out["ram_available_gb"] = round(int(mem["MemAvailable"].split()[0]) / 1e6, 1)
    except (OSError, KeyError):
        out["ram_gb"] = out["ram_available_gb"] = None
    try:
        import torch

        cuda = torch.cuda
        out["gpus"] = [
            f"{cuda.get_device_name(i)} {cuda.get_device_properties(i).total_memory / 1e9:.0f} GB"
            for i in range(cuda.device_count())
        ]
    except Exception:
        out["gpus"] = []
    return out


def check_resources(res: dict, local_root: str, need: dict, min_ram_gb: float) -> list[str]:
    problems = []
    free = res["disk_free_gb"].get(str(local_root))
    if free is not None and free < need.get("min_free_gb", 0):
        problems.append(f"{free} GB free under {local_root}, need {need['min_free_gb']}")
    if res.get("ram_gb") is not None and res["ram_gb"] < min_ram_gb:
        problems.append(f"{res['ram_gb']} GB RAM, need {min_ram_gb}")
    if need.get("gpu") and not res["gpus"]:
        problems.append("this sequence trains on GPU: set Accelerator to GPU")
    return problems


# ------------------------------------------------------------------ notebooks


def notebook_cell(
    path: str | Path, *, tag: str | None = None, startswith: str | None = None
) -> str:
    """Source of the one code cell with this tag, or whose source starts with this text."""
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    hits = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if (tag and tag in c.get("metadata", {}).get("tags", [])) or (
            startswith and src.startswith(startswith)
        ):
            hits.append(src)
    if len(hits) != 1:
        raise LookupError(f"{path}: {len(hits)} cells match tag={tag!r} startswith={startswith!r}")
    return hits[0]


def set_visual_ok(signoff_src: str, value: bool) -> str:
    """The G6 sign-off cell with the reviewer's answer in place of its `VISUAL_OK = None`."""
    if not isinstance(value, bool):
        raise ValueError("VISUAL_OK must be True or False after looking at every crop")
    first = "VISUAL_OK = None"
    if not signoff_src.startswith(first):
        raise ValueError("sign-off cell does not start with `VISUAL_OK = None`")
    return f"VISUAL_OK = {value}" + signoff_src[len(first) :]


# ------------------------------------------------------------------ smoke test


SMOKE_TESTS = (
    "tests/test_data_v2.py",
    "tests/test_thinning.py",
    "tests/test_run_notebooks.py",
    "tests/test_drive_mirror.py",
)


def pytest_failures(junit_xml: str | Path, detail_chars: int = 1500) -> list[dict]:
    """Failed and erroring tests from pytest's JUnit XML: id, message and the traceback's end."""
    import xml.etree.ElementTree as ET

    out = []
    for case in ET.parse(junit_xml).getroot().iter("testcase"):
        for bad in list(case.findall("failure")) + list(case.findall("error")):
            out.append(
                {
                    "test": f"{case.get('classname')}::{case.get('name')}",
                    "kind": bad.tag,
                    "message": (bad.get("message") or "").strip()[:500],
                    "detail": (bad.text or "").strip()[-detail_chars:],
                }
            )
    return out


def _check(out: dict, name: str, fn) -> None:
    t0 = time.time()
    try:
        out[name] = {"ok": True, **(fn() or {})}
    except Exception as e:  # report every check, then fail once
        out[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:12000]}
    out[name]["s"] = round(time.time() - t0, 1)


def smoke(mirror: DriveMirror, data_root: str | Path, repo: str | Path, gate_cfg: dict) -> dict:
    """Minutes, no training: Drive read/write, the pinned annotations, the size of what data-v2
    pulls, MEVA video reachability, imports, one RTMPose inference, git state and the CPU tests."""
    import csv
    import sys
    import urllib.request

    data_root, repo, out = Path(data_root), Path(repo), {}

    def layout():
        p = mirror._rc("lsf", "--dirs-only", f"{mirror.remote}:", extra=False)
        if p.returncode:
            raise RuntimeError(p.stderr.strip()[-500:])
        dirs = {d.rstrip("/") for d in p.stdout.split()}
        missing = {"meva-data-repo", "poses", "results"} - dirs
        if missing:
            raise RuntimeError(
                f"not the faceblind-va/data folder: no {sorted(missing)} (has {sorted(dirs)})"
            )
        return {"top_level": sorted(dirs)}

    def pin():
        got = (data_root / "meva-data-repo/ANNOTATION_COMMIT.txt").read_text().strip()
        if got != gate_cfg["dataset"]["ann_commit"]:
            raise RuntimeError(f"annotations on Drive are at {got}, not the pinned commit")
        return {"commit": got[:7]}

    def write_read():
        rel = f"results/kaggle-smoke/{time.strftime('%Y%m%d-%H%M%S')}.json"
        local = data_root / rel
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps({"written": time.time(), "runtime": runtime()}))
        mirror.push(rel)
        if mirror.md5(rel) != hashlib.md5(local.read_bytes()).hexdigest():
            raise RuntimeError("file read back from Drive differs")
        return {"file": rel}

    def sizes():
        return {rel: mirror.size(rel) for rel in ("meva-data-repo", "poses/rtmpose-m-v1")}

    def video():
        from behavior.actions.pose_extract import meva_urls

        clip = next(csv.DictReader(open(repo / "data/splits/val.csv")))["clip_id"]
        for url in meva_urls(f"meva/{clip}.r13.avi"):
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(url, method="HEAD"), timeout=30
                ) as r:
                    return {"clip": clip, "status": r.status}
            except Exception:
                continue
        raise RuntimeError(f"MEVA S3 not reachable for {clip}: is Internet on?")

    def imports():
        import cv2  # noqa: F401
        import nbclient  # noqa: F401
        import onnxruntime
        import torch

        from behavior.actions import (  # noqa: F401
            data_gate,
            pose_migrate,
            thinning_checks,
            window_study,
        )

        return {
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
            "onnxruntime": onnxruntime.get_available_providers(),
        }

    def pose():
        import numpy as np

        from behavior.actions.pose_extract import rtmpose_fn

        k = rtmpose_fn("cpu")(np.zeros((480, 640, 3), np.uint8), [100.0, 100.0, 180.0, 300.0])
        if k.shape != (17, 3):
            raise RuntimeError(f"pose output {k.shape}")
        return {"shape": list(k.shape)}

    def git():
        head = subprocess.run(
            ["git", "log", "--oneline", "-1"], cwd=repo, capture_output=True, text=True
        )
        anc = subprocess.run(
            ["git", "merge-base", "--is-ancestor", gate_cfg["dataset"]["split_v2_commit"], "HEAD"],
            cwd=repo,
        )
        if anc.returncode:
            raise RuntimeError("split v2 commit not in this checkout")
        return {"head": head.stdout.strip()}

    def tests():
        stamp = time.strftime("%Y%m%d-%H%M%S")
        rep = data_root / "results/kaggle-smoke"
        rep.mkdir(parents=True, exist_ok=True)
        xml, log = rep / f"{stamp}-pytest.xml", rep / f"{stamp}-pytest.log"
        p = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-rfE", "--tb=short", f"--junitxml={xml}",
             *SMOKE_TESTS],
            cwd=repo, capture_output=True, text=True,
        )  # fmt: skip
        log.write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
        fails = pytest_failures(xml) if xml.exists() else []
        if p.returncode or fails:
            lines = [f"{f['test']}: {f['message']}\n{f['detail']}" for f in fails]
            raise RuntimeError(
                f"pytest exit {p.returncode}; {len(fails)} failing (full log: {log}):\n"
                + ("\n\n".join(lines) if lines else p.stdout[-3000:] + p.stderr[-2000:])
            )
        return {"summary": p.stdout.strip().splitlines()[-1], "log": str(log)}

    for name, fn in [
        ("drive_layout", layout),
        ("annotation_pin", pin),
        ("drive_write_read", write_read),
        ("drive_sizes", sizes),
        ("meva_video_reachable", video),
        ("imports", imports),
        ("rtmpose", pose),
        ("git", git),
        ("cpu_tests", tests),
    ]:
        _check(out, name, fn)
    out["ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out
