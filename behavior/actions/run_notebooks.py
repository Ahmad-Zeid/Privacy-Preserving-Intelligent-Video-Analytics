"""Run P1 notebooks one after another, unattended, and stop at the first failure.

Used by notebooks/team2/hz-p1-driver.ipynb. Each notebook runs unchanged in its own fresh kernel
(nbclient, preinstalled in Colab), with P1_DRIVER=1 so its setup cells skip what the driver already
did (clone, install, Drive mount). Any exception, including the notebooks' own validation asserts,
stops the sequence: later notebooks never run on unvalidated inputs.

After every cell, and every `save_every_s` seconds while a long cell runs (its printed progress
included), the executed copy is written to `out_dir` together with status.json, so progress is
visible on Drive and survives a disconnect. Outputs of cells tagged with `redact_tags` (person
images) are removed before anything is written, unless `keep_tagged_outputs` is set.

The notebook's kernel is always shut down when its step ends, also when the driver is interrupted
or a cell fails: nbclient alone can leave it running after a KeyboardInterrupt, and an orphaned
kernel keeps writing to the experiment folders (seen 2026-12-07; see behavior/actions/runlock.py).
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path


def _redacted(nb, tags: set[str]):
    import copy

    nb = copy.deepcopy(nb)
    for c in nb.cells:
        if c.cell_type == "code" and tags & set(c.metadata.get("tags", [])):
            c.outputs = []
    return nb


def _version(v: str) -> tuple[int, ...]:
    out = []
    for part in v.split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def _shutdown_kernel(client) -> None:
    """Stop the notebook's kernel and its process tree if still alive (idempotent, never raises).

    nbclient's manager may be async (`shutdown_kernel` then returns a coroutine), and the launched
    process can be a launcher whose child is the real kernel, so the tree is also killed."""
    import inspect

    km = getattr(client, "km", None)
    if km is None:
        return
    pid = getattr(getattr(km, "provisioner", None), "pid", None)
    tree = []
    try:
        import psutil

        if pid:
            root = psutil.Process(pid)
            tree = [root, *root.children(recursive=True)]
    except Exception:
        pass
    try:
        if km.has_kernel:
            res = km.shutdown_kernel(now=True)
            if inspect.isawaitable(res):
                from jupyter_core.utils import run_sync

                run_sync(lambda: res)()
    except Exception:  # cleanup must not hide the step's own outcome
        pass
    for p in tree:
        try:
            p.kill()
        except Exception:
            pass


def run_sequence(
    notebooks: list[str | Path],
    cwd: str | Path,
    out_dir: str | Path,
    redact_tags: tuple[str, ...] = ("person-images",),
    keep_tagged_outputs: bool = False,
    kernel_name: str = "python3",
    cell_timeout_s: int | None = None,
    save_every_s: float = 300,
) -> dict:
    """Execute `notebooks` in order. Returns (and writes to out_dir/status.json) one entry per
    notebook: ok / failed / not_run, duration, cells run, and the failing cell and error."""
    import nbclient
    import nbformat
    from nbclient import NotebookClient

    if _version(nbclient.__version__) < (0, 6):  # on_cell_executed is 0.6+
        raise RuntimeError(
            f"nbclient {nbclient.__version__} is too old: it ignores the cell hook, so the failing "
            "cell and progress would not be recorded. pip install -U 'nbclient>=0.10' and restart "
            "the kernel"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tags = set() if keep_tagged_outputs else set(redact_tags)
    os.environ["P1_DRIVER"] = "1"  # inherited by each notebook's kernel
    status = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": []}
    steps = [{"notebook": str(n), "state": "not_run"} for n in notebooks]
    status["steps"] = steps

    lock = threading.Lock()

    def write(nb=None, path=None):
        with lock:
            if nb is not None:
                nbformat.write(_redacted(nb, tags), str(path))
            (out_dir / "status.json").write_text(json.dumps(status, indent=2))

    failed = False
    for i, (nb_path, step) in enumerate(zip(notebooks, steps, strict=True)):
        if failed:
            break
        nb = nbformat.read(str(Path(cwd) / nb_path), as_version=4)
        dst = out_dir / f"{i + 1:02d}-{Path(nb_path).name}"
        step.update(state="running", output=str(dst), cells_run=0, t0=time.time())
        write()

        def on_cell(cell, cell_index, execute_reply, step=step, nb=nb, dst=dst):
            step["cells_run"] = cell_index + 1
            write(nb, dst)

        client = NotebookClient(
            nb,
            timeout=cell_timeout_s,
            kernel_name=kernel_name,
            resources={"metadata": {"path": str(cwd)}},
            on_cell_executed=on_cell,
        )
        stop = threading.Event()

        def autosave(nb=nb, dst=dst, stop=stop):
            while not stop.wait(save_every_s):
                try:
                    write(nb, dst)
                except Exception:  # a failed periodic save must never stop the run
                    pass

        saver = threading.Thread(target=autosave, daemon=True)
        saver.start()
        try:
            client.execute()
            step["state"] = "ok"
        except BaseException as e:  # CellExecutionError, timeouts, kernel death, KeyboardInterrupt
            failed = True
            step["state"] = "failed"
            step["failed_cell"] = step["cells_run"]  # 1-based index among the notebook's cells
            step["error"] = f"{type(e).__name__}: {str(e)[-3000:]}"
            if isinstance(e, KeyboardInterrupt):
                step["error"] = "interrupted"
        finally:
            _shutdown_kernel(client)
            stop.set()
            saver.join()
            step["duration_s"] = round(time.time() - step.pop("t0"), 1)
            write(nb, dst)
    status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    status["ok"] = all(s["state"] == "ok" for s in steps)
    write()
    return status


def preflight(work_dir: str | Path, kernel_name: str = "python3") -> dict:
    """Seconds, before any long download: run a two-cell notebook through `run_sequence` itself
    (nbclient version, kernel start, the cell hook, status.json, the executed copy) and check the
    hook saw both cells and the second cell's output arrived. Raises if anything is off."""
    import nbclient
    import nbformat

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell("x = 20"), nbformat.v4.new_code_cell("print(x + 22)")]
    nbformat.write(nb, str(work / "preflight.ipynb"))
    status = run_sequence(["preflight.ipynb"], work, work / "out", kernel_name=kernel_name,
                          save_every_s=60)  # fmt: skip
    step = status["steps"][0]
    done = nbformat.read(str(work / "out/01-preflight.ipynb"), as_version=4)
    printed = "".join(o.get("text", "") for o in done.cells[1].get("outputs", []))
    if not (status["ok"] and step.get("cells_run") == 2 and printed.strip() == "42"):
        raise RuntimeError(f"nbclient {nbclient.__version__} preflight failed: {step}, {printed!r}")
    return {"nbclient": nbclient.__version__, "cells_run": 2, "seconds": step["duration_s"]}
