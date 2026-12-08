"""Drive without a Drive mount: run the P1 notebooks on Kaggle (configs/actions/kaggle.yaml).

On Colab, DATA_ROOT is the mounted Drive folder `faceblind-va/data`. Kaggle has no Drive mount, so
DATA_ROOT there is a local mirror of that folder kept with rclone:

- `pull(rel)` copies one Drive file or folder to the mirror before a sequence runs (only what the
  sequence reads; a missing path is fine). rclone checks every transfer's hash;
- `autosync(rels)` pushes the sequence's outputs back every `every_s` while it runs, and once more
  when it ends (also on failure), so a killed session loses at most one interval;
- only `rclone copy` / `copyto` are used: nothing on Drive is deleted, and `never_push` folders
  (read-only inputs, superseded results) are refused.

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
import threading
import time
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


class DriveMirror:
    """Local mirror of the Drive data folder. `runner` is subprocess.run (replaced in tests)."""

    def __init__(
        self, rclone, conf, remote, local_root, flags=(), never_push=(), runner=subprocess.run
    ):
        self.rclone, self.conf, self.remote = str(rclone), str(conf), remote
        self.root = Path(local_root)
        self.flags, self.never_push, self.runner = list(flags), tuple(never_push), runner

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

    def pull(self, rel: str, files: list[str] | None = None) -> dict:
        """Drive -> mirror. `files` (names relative to `rel`) restricts a folder pull."""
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

    def md5(self, rel: str) -> str:
        p = self._rc("md5sum", self._r(rel), extra=False)
        if p.returncode:
            raise RuntimeError(f"rclone md5sum {rel}: {p.stderr.strip()[-500:]}")
        return p.stdout.split()[0]

    @contextmanager
    def autosync(self, rels: list[str], every_s: float, retry_s: float = 10):
        """Push `rels` every `every_s` in a thread while the body runs, then a final push with
        retries. The final push runs also when the body raises; its failure is raised loudly."""
        state = {"pushes": 0, "errors": [], "last_ok": None}
        stop = threading.Event()

        def push_all():
            for rel in rels:
                self.push(rel)

        def loop():
            while not stop.wait(every_s):
                try:
                    push_all()
                    state["pushes"] += 1
                    state["last_ok"] = time.strftime("%H:%M:%S")
                except Exception as e:  # keep going: the next round or the final push retries
                    state["errors"].append(f"{time.strftime('%H:%M:%S')} {e}"[:500])

        th = threading.Thread(target=loop, daemon=True)
        th.start()
        try:
            yield state
        finally:
            stop.set()
            th.join()
            last = None
            for attempt in range(3):
                try:
                    push_all()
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
