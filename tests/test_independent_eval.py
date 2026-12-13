"""P1's independent evaluation mode: off by default, marked, keeps the frozen-weight check."""

import json

import pytest

from behavior.actions import final_eval as fe
from behavior.actions import independent_eval as ie


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(fe, "require_accepted", fe.require_accepted)  # restored after the test
    (tmp_path / "d.md").write_text("# 0010\n\n- **Status:** Proposed\n")
    (tmp_path / "p.md").write_text(f"# protocol\n\n{ie.MARK}\n")
    cfg = {
        "decision": "d.md",
        "fuse_with": "rgb",
        "selected": {"runs": ["s0", "s1"]},
        "frozen_fusion_weights": {"rgb": {"s0": 0.5, "s1": 0.5}},
        "out_dir": "results/p1-final",
        "independent": {"protocol": "p.md", "out_dir": "results/p1-independent"},
    }
    return tmp_path, cfg


def test_team_gate_unchanged_without_the_mode(repo, monkeypatch):
    root, cfg = repo
    monkeypatch.delenv(ie.ENV, raising=False)
    assert not ie.requested()
    with pytest.raises(PermissionError, match="Proposed"):
        fe.require_frozen({**cfg, "decision": str(root / "d.md")})


def test_activate_marks_and_redirects(repo, monkeypatch):
    root, cfg = repo
    monkeypatch.setenv(ie.ENV, "independent")
    assert ie.requested()
    cfg2, rec = ie.activate(cfg, root)
    assert cfg2["out_dir"] == "results/p1-independent" and cfg["out_dir"] == "results/p1-final"
    assert rec["official"] is False and rec["decision_status_at_run"] == "Proposed"
    assert rec["_gate_calls"] == ["Proposed"]
    path = ie.stamp(root / "out", rec)
    saved = json.loads(path.read_text())
    assert saved["mode"] == "independent" and "_gate_calls" not in saved
    assert "Proposed" in (root / "d.md").read_text()  # the decision is never edited


def test_still_requires_frozen_weights(repo):
    root, cfg = repo
    cfg["frozen_fusion_weights"]["rgb"]["s1"] = None
    with pytest.raises(PermissionError, match="not frozen"):
        ie.activate(cfg, root)


def test_refuses_without_protocol(repo):
    root, cfg = repo
    (root / "p.md").write_text("no mark")
    with pytest.raises(PermissionError, match="protocol"):
        ie.activate(cfg, root)
