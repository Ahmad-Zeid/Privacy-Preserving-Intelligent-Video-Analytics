"""The synthetic scenario check runs end to end (rules always; P3's model only if its checkpoint
is on disk). One scene per story kind; CPU, no downloads."""

from pathlib import Path

import pytest

pytest.importorskip("torch")  # behavior.run's learned ownership imports torch lazily; scenes don't

from evaluation.team2 import event_scenarios as es  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "outputs/ownership_models/transformer-s0/model.pt"


def test_scenarios_score_rules_against_the_scripted_ownership():
    res = es.run(1, None, 0.3, 0.5, long_stay_s=65.0)
    assert res["scenes_per_story"] == dict.fromkeys(es.STORIES, 1)
    assert set(res["vs_oracle"]) == {"rules"} and res["model"] is None
    oracle_types = {
        t for k, v in res["scenes_with_event"].items() if k.endswith("/oracle") for t in v
    }
    assert "restricted_zone_entry" in oracle_types  # the zones file is used
    assert res["events"]["oracle"] > 0


@pytest.mark.skipif(not MODEL.exists(), reason="P3 ownership checkpoint not on disk")
def test_scenarios_run_the_learned_ownership_when_present():
    res = es.run(1, MODEL, 0.3, 0.5, long_stay_s=65.0)
    assert set(res["vs_oracle"]) == {"rules", "model"}
