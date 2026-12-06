"""Is this GPU worth it? About 10 minutes of real work, then the whole job predicted in hours and $.

    from perception.speed_test import speed_test
    speed_test(data_root="/content/data")   # after a few videos are labeled (notebook block 3)

It times SAM 3 on labeled pictures and two short RF-DETR trainings (the difference between them is
the time per picture, without start-up time), watches how busy the GPU is, and compares with the
Colab T4 in configs/speed_test.yaml. A GPU that is busy less than 70% of the time is waiting for the
CPU (too few cores to prepare pictures): a faster GPU would not help then.
"""

from __future__ import annotations

import copy
import json
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from perception.labeling.sam3_labels import REPO

CONFIG = REPO / "configs/speed_test.yaml"


class GpuBusy:
    """Share of time the GPU is computing, sampled every second while the block runs."""

    def __enter__(self):
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def _watch(self) -> None:
        q = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
        while not self._stop.wait(1):
            try:
                out = subprocess.run(q, capture_output=True, text=True).stdout.split()
            except FileNotFoundError:  # no NVIDIA GPU here
                return
            if out:
                self.samples.append(float(out[0]))

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    @property
    def busy(self) -> float | None:
        """While it works: seconds with 0% (loading the model, between runs) are left out."""
        working = [x for x in self.samples if x > 0]
        return statistics.mean(working) / 100 if working else None


def sam3_seconds_per_frame(label_config: Path, data_root: Path, frames: int) -> float:
    import cv2

    from perception.labeling.sam3_labels import Sam3Labeler

    cfg = yaml.safe_load(label_config.read_text())
    pictures = sorted((data_root / cfg["output"] / "train").rglob("*.jpg"))[: frames + 3]
    if len(pictures) < frames + 3:
        raise FileNotFoundError(f"label a few videos first: {len(pictures)} pictures found")
    labeler = Sam3Labeler(cfg)
    times = []
    for p in pictures:
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        start = time.perf_counter()
        labeler(rgb)
        times.append(time.perf_counter() - start)
    return statistics.median(times[3:])


def speed_dataset(dataset: Path, out: Path, n_train: int, n_valid: int = 32) -> Path:
    """n pictures linked from a labeled dataset, repeated when it has fewer."""
    for split, n in (("train", n_train), ("valid", n_valid)):
        coco = json.loads((dataset / split / "_annotations.coco.json").read_text())
        images, anns = [], []
        by_image: dict[int, list] = {}
        for a in coco["annotations"]:
            by_image.setdefault(a["image_id"], []).append(a)
        (out / split).mkdir(parents=True)
        for i in range(n):
            image = coco["images"][i % len(coco["images"])]
            name = f"{i}.jpg"
            (out / split / name).symlink_to((dataset / split / image["file_name"]).resolve())
            images.append(image | {"id": i + 1, "file_name": name})
            for a in by_image.get(image["id"], []):
                anns.append(a | {"id": len(anns) + 1, "image_id": i + 1})
        coco |= {"images": images, "annotations": anns}
        (out / split / "_annotations.coco.json").write_text(json.dumps(coco))
    return out


def train_seconds_per_picture(
    detector_config: Path, data_root: Path, sizes: list[int]
) -> tuple[float, float | None]:
    """Seconds per training picture (slope between two short runs) and how busy the GPU was."""
    from perception.detector.train import train

    base = yaml.safe_load(detector_config.read_text())
    took = []
    with tempfile.TemporaryDirectory() as tmp, GpuBusy() as gpu:
        for n in [sizes[0] // 4, *sizes]:  # the first only warms up (downloads, GPU kernels)
            name = f"speed-{n}"
            speed_dataset(data_root / base["dataset"], Path(tmp) / name, n)
            cfg = copy.deepcopy(base) | {"name": name, "dataset": name, "labels": {}}
            cfg["train"] |= {"epochs": 1, "early_stopping": False}
            config = Path(tmp) / f"{name}.yaml"
            config.write_text(yaml.safe_dump(cfg))
            start = time.perf_counter()
            train(config, tmp, out_dir=Path(tmp) / f"run-{n}")
            took.append(time.perf_counter() - start)
    print(f"short trainings of {sizes}: {took[1]:.0f} s and {took[2]:.0f} s")
    return (took[2] - took[1]) / (sizes[1] - sizes[0]), gpu.busy


def predict(measured: dict[str, Any], s: dict[str, Any]) -> dict[str, Any]:
    """The whole job on this GPU, next to the T4, from the measured speeds."""
    ref, job = s["reference"], s["job"]
    score = s["scoring_vs_training"]

    def round_minutes(train_pics: int, valid_pics: int) -> float:
        return measured["train_s"] * (train_pics + score * valid_pics) / 60

    label_h = measured["sam3_s"] * job["frames_to_label"] / 3600
    train_h = round_minutes(job["train_pictures"], job["valid_pictures"]) * job["rounds"] / 60
    same_round = round_minutes(ref["round_train_pictures"], ref["round_valid_pictures"])
    price = s["price_per_hour"].get(measured["gpu"])
    return {
        "sam3_faster": ref["sam3_seconds_per_frame"] / measured["sam3_s"],
        "train_faster": ref["round_minutes"] / same_round,
        "label_hours": label_h,
        "train_hours": train_h,
        "dollars": None if price is None else price * (label_h + train_h),
        "t4_hours": ref["sam3_seconds_per_frame"] * job["frames_to_label"] / 3600
        + ref["round_minutes"]
        * job["train_pictures"]
        / ref["round_train_pictures"]
        * job["rounds"]
        / 60,
    }


def speed_test(
    data_root: str | Path,
    label_config: str | Path = REPO / "configs/labeling/sam3_pseudo_v1.yaml",
    detector_config: str | Path = REPO / "configs/detector/rfdetr_m_pseudolabel.yaml",
    settings: str | Path = CONFIG,
) -> dict[str, Any]:
    import torch

    s = yaml.safe_load(Path(settings).read_text())
    gpu = torch.cuda.get_device_name()
    sam3_s = sam3_seconds_per_frame(Path(label_config), Path(data_root), s["sam3_frames"])
    torch.cuda.empty_cache()
    train_s, busy = train_seconds_per_picture(
        Path(detector_config), Path(data_root), s["train_pictures"]
    )
    measured = {"gpu": gpu, "sam3_s": sam3_s, "train_s": train_s, "busy": busy}
    out = measured | predict(measured, s)
    print(report(out, s["reference"]["gpu"]))
    return out


def report(r: dict[str, Any], ref_gpu: str) -> str:
    lines = [
        f"GPU: {r['gpu']}",
        f"SAM 3:    {r['sam3_s']:.2f} s a frame, {r['sam3_faster']:.1f}x the {ref_gpu}",
        f"Training: {r['train_s'] * 1000:.0f} ms a picture, {r['train_faster']:.1f}x the {ref_gpu}",
    ]
    if r["busy"] is not None:
        lines.append(f"GPU busy while training: {r['busy']:.0%}")
    total = r["label_hours"] + r["train_hours"]
    job = f"Whole job: labeling {r['label_hours']:.1f} h + training {r['train_hours']:.1f} h"
    job += f" = {total:.1f} h (T4: about {r['t4_hours']:.0f} h)"
    lines.append(job + (f", about ${r['dollars']:.0f}" if r["dollars"] is not None else ""))
    worth = min(r["sam3_faster"], r["train_faster"]) >= 2
    if r["busy"] is not None and r["busy"] < 0.7:
        verdict = (
            "NO: the GPU waits for the CPU. A machine with more CPU cores would help, not this"
        )
    else:
        verdict = "YES: at least 2x faster" if worth else "NO: less than 2x faster than the T4"
    lines.append(f"Worth it: {verdict}")
    return "\n".join(lines)
