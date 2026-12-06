"""Run P1 notebooks one after another, unattended, and stop at the first failure.

Used by notebooks/team2/hz-p1-driver.ipynb. Each notebook runs unchanged in its own fresh kernel
(nbclient, preinstalled in Colab), with P1_DRIVER=1 so its setup cells skip what the driver already
did (clone, install, Drive mount). Any exception, including the notebooks' own validation asserts,
stops the sequence: later notebooks never run on unvalidated inputs.

After every cell, and every `save_every_s` seconds while a long cell runs (its printed progress
included), the executed copy is written to `out_dir` together with status.json, so progress is
visible on Drive and survives a disconnect. Outputs of cells tagged with `redact_tags` (person
images) are removed before anything is written, unless `keep_tagged_outputs` is set.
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
    import nbformat
    from nbclient import NotebookClient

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
            stop.set()
            saver.join()
            step["duration_s"] = round(time.time() - step.pop("t0"), 1)
            write(nb, dst)
    status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    status["ok"] = all(s["state"] == "ok" for s in steps)
    write()
    return status
