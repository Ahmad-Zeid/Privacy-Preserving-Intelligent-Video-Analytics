"""P2 Qwen3-VL zero-shot baseline: sampling, probabilities and output format (no model download)."""

import csv
import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")  # CI installs the base extra only
pytest.importorskip("torch")
pytest.importorskip("torchvision")

from behavior.actions import qwen_actions as q  # noqa: E402
from behavior.actions.mvit_train import CLASSES  # noqa: E402


def _clips(root, per_class=3):
    rows = []
    for c in CLASSES:
        for k in range(per_class):
            path = root / f"{c}_{k}.mp4"
            out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (224, 224))
            for _ in range(40):
                out.write(np.full((224, 224, 3), 90, np.uint8))
            out.release()
            rows.append({"sample_id": f"{c}-{k}", "label": c, "path": path.name})
    with open(root / "index_val.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["sample_id", "label", "path"])
        w.writeheader()
        w.writerows(rows)


def test_balanced_sample_takes_n_per_class():
    rows = [{"sample_id": f"{c}{i}", "label": c} for c in CLASSES for i in range(5)]
    got = q.balanced_sample(rows, 2)
    assert len(got) == 16 and all(sum(r["label"] == c for r in got) == 2 for c in CLASSES)
    assert got == q.balanced_sample(rows, 2)  # same seed, same sample
    assert len(q.balanced_sample(rows, 0)) == 40


def test_letter_probs_is_a_softmax_over_the_letters():
    logits = np.zeros((2, 100))
    logits[0, 13] = 5.0
    ids = list(range(10, 18))
    p = q.letter_probs(logits, ids)
    assert p.shape == (2, 8) and np.allclose(p.sum(1), 1) and p[0].argmax() == 3
    assert np.allclose(p[1], 1 / 8)


def test_prompt_lists_every_class_in_order():
    for i, c in enumerate(CLASSES):
        assert f"{q.LETTERS[i]}. {q.DESCRIPTIONS[c]}" in q.PROMPT


def test_run_writes_mvit_format_and_resumes(tmp_path, monkeypatch):
    clips, out = tmp_path / "clips", tmp_path / "run"
    clips.mkdir()
    _clips(clips)
    calls = []

    def fake_score(model, proc, letter_ids, batch):
        assert all(len(f) == 8 and f[0].shape == (224, 224, 3) for f in batch)
        calls.append(len(batch))
        return np.tile(np.eye(8, dtype=np.float32)[0], (len(batch), 1))

    monkeypatch.setattr(q, "load_qwen", lambda name, dtype: (None, None, list(range(8))))
    monkeypatch.setattr(q, "score_batch", fake_score)
    args = ["--clips", str(clips), "--out", str(out), "--split", "val", "--per-class", "2"]
    args += ["--cache", str(tmp_path / "cache"), "--batch-size", "4"]
    assert q.main(args + ["--limit", "6"]) == 0
    assert q.main(args) == 0
    assert sum(calls) == 16  # the 6 scored first are not scored again
    z = np.load(out / "val_probs.npz")
    assert set(z.files) == {"sample_id", "label", "probs", "classes"}
    assert z["probs"].shape == (16, 8) and list(z["classes"]) == CLASSES
    lines = (out / "val_predictions.csv").read_text().splitlines()
    assert lines[0] == "sample_id,label,pred" and len(lines) == 17
    m = json.loads((out / "val_metrics.json").read_text())
    assert m["n"] == 16 and m["zero_shot"] is True
