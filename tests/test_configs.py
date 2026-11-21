from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CORE_INDICATORS = {
    "unattended_object",
    "abandoned_object",
    "handoff",
    "taken_by_non_owner",
    "object_left_in_zone",
    "restricted_zone_entry",
    "loitering",
}


def test_indicators_yaml_has_core_indicators():
    cfg = yaml.safe_load((CONFIGS / "indicators.yaml").read_text())
    assert CORE_INDICATORS <= set(cfg["indicators"])
    for name, spec in cfg["indicators"].items():
        assert isinstance(spec.get("enabled"), bool), f"{name} needs an `enabled` flag"


def test_zone_files_parse():
    for path in (CONFIGS / "zones").glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        for name, zone in cfg["zones"].items():
            assert len(zone["polygon"]) >= 3, f"{path.name}:{name} polygon needs >= 3 points"
