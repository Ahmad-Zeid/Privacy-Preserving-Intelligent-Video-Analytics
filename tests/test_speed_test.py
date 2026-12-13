"""GPU speed test: the prediction and the verdict (no GPU, no models)."""

import json

import yaml

from perception.speed_test import CONFIG, predict, report, speed_dataset


def test_predict_compares_with_the_t4():
    s = yaml.safe_load(CONFIG.read_text())
    ref = s["reference"]
    # a GPU exactly as fast as the T4 predicts the T4's own job time
    t4_train = ref["round_minutes"] * 60
    t4_train /= ref["round_train_pictures"] + s["scoring_vs_training"] * ref["round_valid_pictures"]
    same = {"gpu": "Tesla T4", "sam3_s": ref["sam3_seconds_per_frame"], "train_s": t4_train}
    p = predict(same, s)
    assert round(p["sam3_faster"], 6) == round(p["train_faster"], 6) == 1
    assert p["dollars"] > 0
    fast = predict(same | {"gpu": "?", "sam3_s": same["sam3_s"] / 4, "train_s": t4_train / 3}, s)
    assert round(fast["train_faster"], 6) == 3 and fast["dollars"] is None
    assert fast["label_hours"] * 4 == p["label_hours"]


def test_report_says_when_the_cpu_is_the_limit():
    r = {"gpu": "NVIDIA L40S", "sam3_s": 0.4, "train_s": 0.03, "sam3_faster": 4.2}
    r |= {"train_faster": 3.0, "label_hours": 2, "train_hours": 3, "t4_hours": 17, "dollars": 12}
    assert "YES" in report(r | {"busy": 0.95}, "Tesla T4")
    assert "waits for the CPU" in report(r | {"busy": 0.4}, "Tesla T4")
    assert "NO: less than 2x" in report(r | {"busy": 0.9, "train_faster": 1.5}, "Tesla T4")


def test_speed_dataset_repeats_pictures(tmp_path):
    for split in ("train", "valid"):
        (tmp_path / "ds" / split / "clip").mkdir(parents=True)
        (tmp_path / "ds" / split / "clip/a.jpg").write_bytes(b"x")
        coco = {"images": [{"id": 5, "file_name": "clip/a.jpg"}], "categories": []}
        coco["annotations"] = [{"id": 1, "image_id": 5, "category_id": 1}]
        (tmp_path / "ds" / split / "_annotations.coco.json").write_text(json.dumps(coco))
    out = speed_dataset(tmp_path / "ds", tmp_path / "speed", 3, 2)
    coco = json.loads((out / "train/_annotations.coco.json").read_text())
    assert [i["id"] for i in coco["images"]] == [1, 2, 3]
    assert [a["image_id"] for a in coco["annotations"]] == [1, 2, 3]
    assert (out / "train/2.jpg").read_bytes() == b"x"
