"""behavior/actions/run_notebooks.py: sequential, stop at first failure, redact person images.
Needs nbclient + ipykernel (preinstalled in Colab); skipped where they are missing."""

import json

import pytest

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")

from behavior.actions.run_notebooks import run_sequence  # noqa: E402


def _nb(path, *cells):
    nb = nbformat.v4.new_notebook()
    for src, tags in cells:
        c = nbformat.v4.new_code_cell(src)
        c.metadata["tags"] = tags
        nb.cells.append(c)
    nbformat.write(nb, str(path))


def test_runs_in_order_stops_at_failure_and_redacts(tmp_path):
    _nb(
        tmp_path / "a.ipynb",
        ("import os; print('driver', os.environ['P1_DRIVER'])", []),
        ("print('a face would be here')", ["person-images"]),
    )
    _nb(tmp_path / "b.ipynb", ("x = 1", []), ("assert x == 2, 'validation failed'", []))
    _nb(tmp_path / "c.ipynb", ("open('ran_c', 'w').write('1')", []))
    out = tmp_path / "out"
    st = run_sequence(["a.ipynb", "b.ipynb", "c.ipynb"], tmp_path, out)

    assert [s["state"] for s in st["steps"]] == ["ok", "failed", "not_run"] and not st["ok"]
    assert "validation failed" in st["steps"][1]["error"]
    assert st["steps"][1]["failed_cell"] == 2  # the assert is b's second cell
    assert not (tmp_path / "ran_c").exists()
    assert json.loads((out / "status.json").read_text())["steps"][2]["state"] == "not_run"
    a = nbformat.read(str(out / "01-a.ipynb"), as_version=4)
    assert "driver 1" in a.cells[0].outputs[0]["text"]
    assert a.cells[1].outputs == []  # person-images outputs never written
    b = nbformat.read(str(out / "02-b.ipynb"), as_version=4)
    assert any("validation failed" in str(o) for o in b.cells[1].outputs)


def test_long_cell_progress_is_saved_while_it_runs(tmp_path):
    started, done = tmp_path / "started", tmp_path / "done"
    _nb(
        tmp_path / "slow.ipynb",
        (
            "import time\nprint('progress 1', flush=True)\n"
            f"open(r'{started}', 'w').close()\ntime.sleep(6)\nopen(r'{done}', 'w').close()",
            [],
        ),
    )
    seen = []
    import threading

    out = tmp_path / "out"

    def peek():  # what is on "Drive" while the cell still runs (kernel start-up time varies)
        import time

        t0 = time.time()
        while not started.exists() and time.time() - t0 < 120:
            time.sleep(0.1)
        time.sleep(2.5)  # > save_every_s: at least one save since the print
        p = out / "01-slow.ipynb"
        seen.append(not done.exists() and p.exists() and "progress 1" in p.read_text())

    th = threading.Thread(target=peek)
    th.start()
    st = run_sequence(["slow.ipynb"], tmp_path, out, save_every_s=1)
    th.join()
    assert st["ok"] and seen == [True]


def test_interrupted_driver_stops_the_notebook_kernel(tmp_path):
    import _thread
    import threading
    import time

    psutil = pytest.importorskip("psutil")
    pid_file = tmp_path / "pid"
    _nb(
        tmp_path / "slow.ipynb",
        (f"import os; open(r'{pid_file}', 'w').write(str(os.getpid()))", []),
        ("import time; time.sleep(60)", []),
    )

    def interrupt():  # Ctrl-C / "Interrupt" on the driver while the long cell runs
        while not pid_file.exists():
            time.sleep(0.1)
        time.sleep(1)
        _thread.interrupt_main()

    threading.Thread(target=interrupt, daemon=True).start()
    st = run_sequence(["slow.ipynb"], tmp_path, tmp_path / "out", save_every_s=1)
    assert st["steps"][0]["state"] == "failed" and st["steps"][0]["error"] == "interrupted"
    pid = int(pid_file.read_text())
    for _ in range(50):  # give the OS a moment to reap it
        if not psutil.pid_exists(pid):
            break
        time.sleep(0.1)
    assert not psutil.pid_exists(pid), "the notebook kernel survived the interrupted driver"


def test_runner_refuses_an_nbclient_without_cell_hooks(tmp_path, monkeypatch):
    import nbclient

    from behavior.actions import run_notebooks as rn

    assert rn._version("0.10.2") == (0, 10, 2) and rn._version("0.5.13") < (0, 6)
    monkeypatch.setattr(nbclient, "__version__", "0.5.13")
    with pytest.raises(RuntimeError, match="too old"):
        run_sequence(["x.ipynb"], tmp_path, tmp_path / "out")
