"""P1's independent test evaluation: the frozen protocol of decision 0010 without its acceptance.

Decision 0010 (test eligibility of Team 2's action models) is Proposed: P1 and P2 approved it,
the other approvers have not. The team's gate (`final_eval.require_accepted`) stays as it is, and
nothing here edits a decision or records an approval. This mode is P1's own, documented deviation
(docs/results/p1-independent-evaluation.md): it runs the same code under every scientific rule of
0010 except the approval count, and marks every output as such.

What changes, only inside a process that called `activate`:
- `final_eval.require_accepted` records the decision's real status instead of refusing;
- results go to `out_dir` of the `independent` block of the config (results/p1-independent), never
  to the official results/p1-final, so an official run stays separate;
- every results folder gets PROTOCOL_DEVIATION.json (decision status at run time, protocol sha256,
  commit), and the report must say "independent evaluation, decision 0010 not accepted".

What does not change: frozen models, window and fusion weight (`require_frozen` still checks the
weights), the val re-check, one scoring run per model (a second launch refuses, as in the official
notebook), the pinned manifest v2, all reporting rules, and the separation of golden labels.

Switched on by the environment variable P1_EVAL_MODE=independent, which the Kaggle driver sets
from the sequence's `eval_mode` (configs/actions/kaggle.yaml). Without it nothing changes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from behavior.actions import final_eval as fe

ENV = "P1_EVAL_MODE"
MODE = "independent"
MARK = "**Mode:** independent P1 evaluation"


def _git_state(repo: str | Path) -> dict:
    """Commit and dirty flag, like train.git_state but without importing torch."""

    def run(*args: str) -> str:
        try:
            r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        except OSError:
            return ""
        return r.stdout.strip()

    return {
        "commit": run("rev-parse", "--short", "HEAD") or "unknown",
        "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
    }


def requested() -> bool:
    return os.environ.get(ENV, "") == MODE


def activate(cfg: dict, repo: str | Path = ".") -> tuple[dict, dict]:
    """Turn the mode on for this process. Returns (config with the independent out_dir, record)."""
    ind = cfg.get("independent") or {}
    protocol = Path(repo) / ind.get("protocol", "")
    if not ind or not protocol.is_file() or MARK not in protocol.read_text(encoding="utf-8"):
        raise PermissionError(
            "independent mode needs the `independent` block of p1_final.yaml and its protocol "
            f"document with the line '{MARK}'"
        )
    status = fe.decision_status(Path(repo) / cfg["decision"])
    record = {
        "mode": MODE,
        "official": False,
        "decision": cfg["decision"],
        "decision_status_at_run": status,
        "deviation": "test scored before decision 0010 is Accepted; every other rule of 0010 kept",
        "protocol": str(ind["protocol"]),
        "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
        "code": _git_state(repo),
        "activated": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    seen: list[str] = []

    def _record(path):  # replaces the refusal for this process only; the status is kept
        seen.append(fe.decision_status(Path(repo) / path))  # relative paths: from the repo

    fe.require_accepted = _record
    record["_gate_calls"] = seen
    fe.require_frozen(cfg)  # the fusion weights must still be frozen and committed
    return {**cfg, "out_dir": ind["out_dir"]}, record


def stamp(out: str | Path, record: dict) -> Path:
    """Write PROTOCOL_DEVIATION.json into a results folder."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "PROTOCOL_DEVIATION.json"
    rec = {k: v for k, v in record.items() if not k.startswith("_")}
    path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return path
