"""One writer per experiment folder.

On 2026-12-07 an interrupted driver left its notebook kernel running, and a second launch trained
into the same folders: two processes appended to one `train_log.jsonl` and overwrote each other's
checkpoints. `RunLock(dir)` refuses a second writer:

- `<dir>/.lock` is created exclusively and holds host, pid, start time and a random token;
- a heartbeat thread refreshes it; the token is re-read after taking the lock and at every
  heartbeat, so a writer that lost the lock (Drive sync, stale takeover) finds out (`check`);
- a lock is stale when its heartbeat is older than `stale_s`, or when it was written on this host
  by a process that no longer exists (e.g. after a Colab runtime restart). Stale locks are taken;
- reentrant within a process (run_study holds the run folder and calls train() on it).
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import uuid
from pathlib import Path

_HELD: dict[str, RunLock] = {}
_GUARD = threading.Lock()


class RunLocked(RuntimeError):
    """Another live process holds the folder."""


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid)
    except ImportError:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


class RunLock:
    def __init__(
        self,
        directory: str | Path,
        stale_s: float = 600,
        heartbeat_s: float = 30,
        settle_s: float = 2,
    ):
        self.dir = Path(directory)
        self.path = self.dir / ".lock"
        self.stale_s, self.heartbeat_s, self.settle_s = stale_s, heartbeat_s, settle_s
        self.token = uuid.uuid4().hex
        self.info = {"host": socket.gethostname(), "pid": os.getpid(), "token": self.token}
        self.lost = False
        self._depth = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _key(self) -> str:
        return str(self.path.resolve())

    def _payload(self) -> str:
        return json.dumps({**self.info, "heartbeat": time.time()})

    def _stale(self, other: dict | None) -> bool:
        if other is None:  # unreadable / half-written: judge by file age
            try:
                return time.time() - self.path.stat().st_mtime > self.stale_s
            except FileNotFoundError:
                return True
        if time.time() - float(other.get("heartbeat", 0)) > self.stale_s:
            return True
        same_host = other.get("host") == self.info["host"]
        return same_host and other.get("pid") != os.getpid() and not _pid_alive(other["pid"])

    def acquire(self) -> RunLock:
        with _GUARD:
            held = _HELD.get(self._key())
            if held is not None:  # reentrant: same process already writes here
                held._depth += 1
                return held
            self.dir.mkdir(parents=True, exist_ok=True)
            self.info["started"] = time.time()
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w") as f:
                    f.write(self._payload())
            except FileExistsError:
                other = _read(self.path)
                if not self._stale(other):
                    raise RunLocked(
                        f"{self.dir} is being written by another process: {other}. Stop it "
                        f"(restart the runtime) or wait {self.stale_s:.0f}s after it died."
                    ) from None
                print(f"taking over stale lock in {self.dir}: {other}")
                tmp = self.path.with_name(f".lock.{self.token}")
                tmp.write_text(self._payload())
                tmp.replace(self.path)
            time.sleep(self.settle_s)  # let a concurrent writer's file land, then verify
            now = _read(self.path)
            if not now or now.get("token") != self.token:
                raise RunLocked(f"lost the race for {self.dir} to {now}")
            self._depth = 1
            _HELD[self._key()] = self
            self._thread = threading.Thread(target=self._beat, daemon=True)
            self._thread.start()
            return self

    def _beat(self) -> None:
        while not self._stop.wait(self.heartbeat_s):
            now = _read(self.path)
            if now is not None and now.get("token") != self.token:
                self.lost = True
                return
            try:
                self.path.write_text(self._payload())
            except OSError:
                pass

    def check(self) -> None:
        """Raise if another process took the folder over since we acquired it."""
        now = _read(self.path)
        if self.lost or (now is not None and now.get("token") != self.token):
            self.lost = True
            raise RunLocked(f"{self.dir}: lock taken over by {now}; stopping this writer")

    def release(self) -> None:
        with _GUARD:
            self._depth -= 1
            if self._depth > 0:
                return
            _HELD.pop(self._key(), None)
            self._stop.set()
            if self._thread:
                self._thread.join(timeout=5)
            now = _read(self.path)
            if now is not None and now.get("token") == self.token:
                self.path.unlink(missing_ok=True)

    def __enter__(self) -> RunLock:
        self._entered = self.acquire()  # the outer holder's lock when reentrant
        return self._entered

    def __exit__(self, *exc) -> None:
        self._entered.release()


def check(directory: str | Path) -> None:
    """`RunLock.check` for the lock this process holds on `directory` (no-op if none)."""
    held = _HELD.get(str((Path(directory) / ".lock").resolve()))
    if held is not None:
        held.check()
