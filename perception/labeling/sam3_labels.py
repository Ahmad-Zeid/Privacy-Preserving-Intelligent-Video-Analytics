"""Label MEVA frames with SAM 3, for training RF-DETR without human labels (P1).

    from perception.labeling.sam3_labels import label
    label(config="configs/labeling/sam3_pseudo_v1.yaml", data_root="/content/data", backup=DRIVE)

or, on a machine with several GPUs: python -m perception.labeling.sam3_labels --help

Needs a GPU and a Hugging Face token (HF_TOKEN) with access to SAM 3. Writes the dataset folder that
perception/detector/train.py reads. Each finished clip is also saved as one archive in `backup`, so
the same command continues after a disconnect, even on a new machine.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from perception.gpus import gpu_env, gpu_ids, run_on_gpus

REPO = Path(__file__).resolve().parents[2]
HELD_OUT = [REPO / "data/splits/golden_clips.txt", REPO / "data/splits/detector_test.txt"]
MEVA = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13"


def clip_url(clip: str) -> str:
    """2018-03-15.14-55-00.15-00-00.bus.G331 is stored under its date and the hour it ends in."""
    date, _, end = clip.split(".")[:3]
    return f"{MEVA}/{date}/{end[:2]}/{clip}.r13.avi"


def check_clips(clips: dict[str, list[str]], held_out: list[Path] = HELD_OUT) -> None:
    test = {c for f in held_out if f.exists() for c in f.read_text().split()}
    used = clips["train"] + clips["valid"]
    if bad := sorted(test & set(used)):
        raise ValueError(f"test clips must not be used for training: {bad}")
    if len(used) != len(set(used)):
        raise ValueError("a clip is listed twice")


def drop_duplicates(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    """Indices to keep, surest first; a box overlapping a surer one by > `iou` is dropped."""
    keep: list[int] = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in np.argsort(-scores):
        for j in keep:
            w = min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0])
            h = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
            inter = max(w, 0) * max(h, 0)
            if inter > iou * (area[i] + area[j] - inter):
                break
        else:
            keep.append(int(i))
    return keep


def to_coco(frames: list[dict[str, Any]], classes: list[str]) -> dict[str, Any]:
    """Frames ({file_name, width, height, boxes, scores, labels}) -> one COCO annotation file."""
    coco: dict[str, Any] = {"images": [], "annotations": []}
    coco["categories"] = [{"id": i + 1, "name": c} for i, c in enumerate(classes)]
    for n, f in enumerate(frames, 1):
        coco["images"].append({"id": n} | {k: f[k] for k in ("file_name", "width", "height")})
        for (x0, y0, x1, y1), score, lab in zip(f["boxes"], f["scores"], f["labels"], strict=True):
            w, h = x1 - x0, y1 - y0
            ann = {"id": len(coco["annotations"]) + 1, "image_id": n, "category_id": lab + 1}
            ann |= {"bbox": [x0, y0, w, h], "area": w * h, "iscrowd": 0, "score": score}
            coco["annotations"].append(ann)
    return coco


class Sam3Labeler:
    def __init__(self, cfg: dict[str, Any]):
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Half precision is several times faster: bf16 where the GPU has it (A100, L4, G4), else
        # fp16 (T4). A frame whose result is not finite is redone in full precision.
        self.dtype = None
        if self.device == "cuda":
            native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            self.dtype = torch.bfloat16 if native_bf16 else torch.float16
        self.redone = 0
        self.model = Sam3Model.from_pretrained(cfg["model"]).to(self.device).eval()
        self.processor = Sam3Processor.from_pretrained(cfg["model"])
        self.words = []  # each word is encoded once, not once per frame
        with torch.inference_mode():
            for c in cfg["classes"]:
                text = self.processor(text=c, return_tensors="pt").to(self.device)
                mask = text["attention_mask"]
                self.words.append((self.model.get_text_features(**text), mask))

    def __call__(self, frame_rgb: np.ndarray) -> dict[str, list]:
        """Boxes (pixels, x0 y0 x1 y1), scores and class numbers found in one frame."""
        h, w = frame_rgb.shape[:2]
        found = self._find(frame_rgb, self.dtype)
        if self.dtype is not None and not all(np.isfinite(a).all() for a in found[:2]):
            self.redone += 1
            found = self._find(frame_rgb, None)
        boxes, conf, labels = found
        xyxy = boxes.clip(0, 1) * [w, h, w, h]
        keep = drop_duplicates(xyxy, conf, self.cfg["duplicate_iou"])
        return {
            "boxes": xyxy[keep].round(1).tolist(),
            "scores": conf[keep].round(3).tolist(),
            "labels": [labels[i] for i in keep],
        }

    def _find(self, frame_rgb: np.ndarray, dtype) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Boxes (0-1, x0 y0 x1 y1), scores and class numbers, in one precision."""
        import torch

        boxes, scores, labels = [], [], []
        half = torch.autocast(self.device, dtype or torch.float32, enabled=dtype is not None)
        with torch.inference_mode(), half:
            image = self.processor(images=frame_rgb, return_tensors="pt").to(self.device)
            vision = self.model.get_vision_features(pixel_values=image["pixel_values"])
            for n, (text, mask) in enumerate(self.words):
                out = self.model(vision_embeds=vision, text_embeds=text, attention_mask=mask)
                score = out.pred_logits.float().sigmoid() * out.presence_logits.float().sigmoid()
                score = score[0]
                sure = score > self.cfg["score_threshold"]
                boxes.append(out.pred_boxes[0][sure].float().cpu().numpy())
                scores.append(score[sure].float().cpu().numpy())
                labels += [n] * int(sure.sum())
        return np.concatenate(boxes), np.concatenate(scores).astype(float), labels


def read_frames(video: Path, every_seconds: float) -> Iterator[tuple[int, np.ndarray]]:
    """(frame number, BGR frame) every `every_seconds` of video."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open {video}")
    step, i = max(round(cap.get(cv2.CAP_PROP_FPS) * every_seconds), 1), 0
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                yield i, frame
        i += 1
    cap.release()


def download_frames(clip: str, every_seconds: float) -> list[tuple[int, np.ndarray]]:
    """Download one clip (3 tries) and return its sampled frames."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "clip.avi"
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(clip_url(clip), video)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(5)
        return list(read_frames(video, every_seconds))


def prefetch(items: list[str], load: Callable[[str], Any], ahead: int) -> Iterator[tuple[str, Any]]:
    """Yield (item, load(item)) in order, loading up to `ahead` items in the background."""
    with ThreadPoolExecutor(ahead) as pool:
        rest, queue = iter(items), deque()
        while True:
            while len(queue) < ahead and (item := next(rest, None)) is not None:
                queue.append((item, pool.submit(load, item)))
            if not queue:
                return
            item, future = queue.popleft()
            yield item, future.result()


def label_clip(
    clip: str, frames: list[tuple[int, np.ndarray]], labeler, split_dir: Path, max_width: int
) -> list[dict[str, Any]]:
    """Label a clip's frames and save them as JPEG, shrunk to max_width, in split_dir/<clip>/."""
    import cv2

    (split_dir / clip).mkdir(parents=True, exist_ok=True)
    out = []
    for i, bgr in frames:
        found = labeler(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        scale = min(1.0, max_width / bgr.shape[1])
        small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        name = f"{clip}/{i:05d}.jpg"
        cv2.imwrite(str(split_dir / name), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        found["boxes"] = [[round(v * scale, 1) for v in b] for b in found["boxes"]]
        out.append({"file_name": name, "width": small.shape[1], "height": small.shape[0]} | found)
    return out


def save_archive(out: Path, split: str, clip: str, archive: Path) -> None:
    """Pack a finished clip into one file. Written under another name first: never half a file."""
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "clip.tar"
        with tarfile.open(local, "w") as tar:
            for part in (f"{split}/{clip}", f"clips/{clip}.json"):
                tar.add(out / part, arcname=part)
        partial = archive.with_suffix(".part")
        shutil.copyfile(local, partial)
        os.replace(partial, archive)


def label(
    config: str | Path,
    data_root: str | Path,
    backup: str | Path | None = None,
    max_clips: int | None = None,
    labeler=None,
    shard: tuple[int, int] | None = None,
    splits: tuple[str, ...] | None = None,
) -> Path:
    """Label the config's clips, return the dataset folder. `max_clips` per split: for a trial.

    `shard` (i, n): only every n-th clip, starting at i, and no annotation files. Then run once more
    without it to put the parts together.
    """
    cfg = yaml.safe_load(Path(config).read_text())
    clips = {s: (REPO / f).read_text().split() for s, f in cfg["clips"].items()}
    check_clips(clips)
    if splits is not None and set(splits) - clips.keys():
        raise ValueError(f"unknown splits: {set(splits) - clips.keys()}")
    out = Path(data_root) / cfg["output"]
    (out / "clips").mkdir(parents=True, exist_ok=True)
    saved = Path(backup) / cfg["output"] if backup else out
    saved.mkdir(parents=True, exist_ok=True)
    cfg_file = saved / "config.json"
    if cfg_file.exists() and json.loads(cfg_file.read_text()) != cfg:
        raise ValueError(f"{saved} was made with other settings: use a new `output`")
    if not cfg_file.exists():
        cfg_file.write_text(json.dumps(cfg, indent=2) + "\n")

    for split, ids in clips.items():
        if splits is not None and split not in splits:
            continue
        random.Random(0).shuffle(ids)  # so a part of the list is already a varied dataset
        ids = ids[:max_clips]
        if shard:
            ids = ids[shard[0] :: shard[1]]
        todo = []
        for clip in ids:
            archive = saved / f"{clip}.tar"
            if not (out / f"clips/{clip}.json").exists():
                if archive.exists():
                    with tarfile.open(archive) as tar:
                        tar.extractall(out, filter="data")
                else:
                    todo.append(clip)
        print(
            f"{split}: {len(ids) - len(todo)} clips already done, {len(todo)} to label", flush=True
        )
        every = cfg["every_seconds"][split]
        if todo:
            labeler = labeler or Sam3Labeler(cfg)
        start = time.perf_counter()
        loaded = prefetch(todo, lambda c, e=every: download_frames(c, e), cfg["download_workers"])
        for n, (clip, frames) in enumerate(loaded, 1):
            took = time.perf_counter()
            found = label_clip(clip, frames, labeler, out / split, cfg["max_width"])
            took = time.perf_counter() - took
            (out / f"clips/{clip}.json").write_text(json.dumps(found))
            if backup:
                save_archive(out, split, clip, saved / f"{clip}.tar")
            boxes = sum(len(f["boxes"]) for f in found)
            left = (time.perf_counter() - start) / n * (len(todo) - n) / 60
            line = f"{split} {n}/{len(todo)} {clip}: {len(found)} frames, {boxes} boxes"
            speed = f"{took:.0f} s ({took / max(len(found), 1):.1f} s a frame)"
            redone = f", {labeler.redone} frames redone" if getattr(labeler, "redone", 0) else ""
            print(
                f"{line}, {speed}{redone}, {left // 60:.0f} h {left % 60:.0f} min left", flush=True
            )
        if shard:
            continue
        done = [f for c in ids for f in json.loads((out / f"clips/{c}.json").read_text())]
        (out / split).mkdir(exist_ok=True)
        ann = json.dumps(to_coco(done, cfg["classes"]))
        (out / split / "_annotations.coco.json").write_text(ann)
    return out


def label_on_all_gpus(
    config: str | Path,
    data_root: str | Path,
    backup: str | Path | None = None,
    max_clips: int | None = None,
    gpus: list[str] | None = None,
) -> Path:
    """Like label(), with one process per GPU."""
    gpus = gpus or gpu_ids()
    if len(gpus) > 1:
        label(
            config, data_root, backup, max_clips=0
        )  # writes the settings file once, labels nothing
        cmd = [sys.executable, "-m", "perception.labeling.sam3_labels"]
        cmd += [
            "--config",
            str(Path(config).resolve()),
            "--data-root",
            str(Path(data_root).resolve()),
        ]
        cmd += ["--backup", str(Path(backup).resolve())] if backup else []
        cmd += ["--max-clips", str(max_clips)] if max_clips is not None else []

        def work(i, gpu):
            part = [*cmd, "--shard", str(i), str(len(gpus))]
            subprocess.run(part, env=gpu_env(gpu), cwd=REPO, check=True)

        run_on_gpus(range(len(gpus)), work, gpus)
    return label(config, data_root, backup, max_clips)


def preview(dataset_dir: str | Path, split: str = "train", n: int = 8) -> list[np.ndarray]:
    """n evenly spaced labeled frames (RGB), to check the labels by eye. People get a thin green
    box without text (crowds stay readable); objects a coloured box and their name; the top line
    counts what was found."""
    import cv2

    folder = Path(dataset_dir) / split
    coco = json.loads((folder / "_annotations.coco.json").read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    palette = [(0, 0, 255), (255, 0, 255), (0, 165, 255), (255, 255, 0), (255, 0, 0), (0, 255, 255)]
    font = cv2.FONT_HERSHEY_SIMPLEX
    out = []
    for image in coco["images"][:: max(len(coco["images"]) // n, 1)][:n]:
        bgr = cv2.imread(str(folder / image["file_name"]))
        anns = [a for a in coco["annotations"] if a["image_id"] == image["id"]]
        counts: dict[str, int] = {}
        for a in sorted(anns, key=lambda a: names[a["category_id"]] != "person"):
            name = names[a["category_id"]]
            counts[name] = counts.get(name, 0) + 1
            x, y, w, h = map(round, a["bbox"])
            if name == "person":
                cv2.rectangle(bgr, (x, y), (x + w, y + h), (0, 200, 0), 1)
                continue
            color = palette[a["category_id"] % len(palette)]
            cv2.rectangle(bgr, (x, y), (x + w, y + h), color, 2)
            text = f"{name} {a['score']:.1f}"
            (tw, th), _ = cv2.getTextSize(text, font, 0.5, 1)
            top = max(y - th - 6, 0)
            cv2.rectangle(bgr, (x, top), (x + tw + 4, top + th + 6), color, -1)
            cv2.putText(bgr, text, (x + 2, top + th + 2), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        summary = ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(
            bgr, summary or "nothing found", (8, 21), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA
        )
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--backup", type=Path)
    p.add_argument("--max-clips", type=int, help="per split: for a trial")
    p.add_argument("--shard", type=int, nargs=2, metavar=("I", "N"), help="used for each GPU")
    a = p.parse_args(argv)
    if a.shard:
        label(a.config, a.data_root, a.backup, a.max_clips, shard=tuple(a.shard))
    else:
        label_on_all_gpus(a.config, a.data_root, a.backup, a.max_clips)


if __name__ == "__main__":
    main()
