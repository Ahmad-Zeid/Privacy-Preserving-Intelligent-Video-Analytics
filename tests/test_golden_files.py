"""The committed golden set files: every clip held out, (A) complete."""

from pathlib import Path

import yaml

from perception.labeling import golden_sample as gs

ROOT = Path(__file__).resolve().parents[1]


def test_written_golden_files_are_all_held_out():
    cfg = yaml.safe_load(gs.CONFIG.read_text())
    test = set((ROOT / cfg["clips"]).read_text().split())
    path = ROOT / cfg["outputs"]["clips"]
    golden = path.read_text().split()
    assert golden and set(golden) <= test
    detection = (ROOT / cfg["outputs"]["detection"]).read_text().splitlines()[1:]
    assert len(detection) == cfg["detection"]["frames"]
    orders = [int(line.split(",")[0]) for line in detection]
    assert orders == list(range(1, len(detection) + 1))  # labeling order, header first column
