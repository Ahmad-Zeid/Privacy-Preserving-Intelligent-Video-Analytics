"""Label MEVA frames with SAM 3, for training RF-DETR without human labels (P1).

    from perception.labeling.sam3_labels import label
    label(config="configs/labeling/sam3_pseudo_v1.yaml", data_root=DATA_ROOT)

Needs a GPU and a Hugging Face token (HF_TOKEN) with access to SAM 3. Writes the dataset folder that
perception/detector/train.py reads. Finished clips are skipped when the same command runs again.
"""

from __future__ import annotations

import json
import tempfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
GOLDEN = REPO / "data/splits/golden_clips.txt"
MEVA = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13"


def clip_url(clip: str) -> str:
    """2018-03-15.14-55-00.15-00-00.bus.G331 is stored under its date and the hour it ends in."""
    date, _, end = clip.split(".")[:3]
    return f"{MEVA}/{date}/{end[:2]}/{clip}.r13.avi"


def check_clips(clips: dict[str, list[str]], golden_file: Path = GOLDEN) -> None:
    golden = set(golden_file.read_text().split()) if golden_file.exists() else set()
    used = clips["train"] + clips["valid"]
    if bad := sorted(golden & set(used)):
        raise ValueError(f"golden test clips must not be used for training: {bad}")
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
        self.model = Sam3Model.from_pretrained(cfg["model"]).to(self.device).eval()
        self.processor = Sam3Processor.from_pretrained(cfg["model"])
        self.words = [
            self.processor(text=c, return_tensors="pt").to(self.device) for c in cfg["classes"]
        ]

    def __call__(self, frame_rgb: np.ndarray) -> dict[str, list]:
        """Boxes (pixels, x0 y0 x1 y1), scores and class numbers found in one frame."""
        import torch

        h, w = frame_rgb.shape[:2]
        boxes, scores, labels = [], [], []
        with torch.inference_mode():
            image = self.processor(images=frame_rgb, return_tensors="pt").to(self.device)
            vision = self.model.get_vision_features(pixel_values=image["pixel_values"])
            for n, word in enumerate(self.words):
                out = self.model(
                    vision_embeds=vision,
                    input_ids=word["input_ids"],
                    attention_mask=word["attention_mask"],
                )
                score = (out.pred_logits.sigmoid() * out.presence_logits.sigmoid())[0]
                sure = score > self.cfg["score_threshold"]
                boxes.append(out.pred_boxes[0][sure].float().cpu().numpy())
                scores.append(score[sure].float().cpu().numpy())
                labels += [n] * int(sure.sum())
        xyxy = np.concatenate(boxes).clip(0, 1) * [w, h, w, h]
        conf = np.concatenate(scores).astype(float)
        keep = drop_duplicates(xyxy, conf, self.cfg["duplicate_iou"])
        return {
            "boxes": xyxy[keep].round(1).tolist(),
            "scores": conf[keep].round(3).tolist(),
            "labels": [labels[i] for i in keep],
        }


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


def label_clip(clip: str, labeler, out_dir: Path, every_seconds: float) -> list[dict[str, Any]]:
    """Download one clip, save its sampled frames as JPEG in out_dir and label them."""
    import cv2

    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "clip.avi"
        urllib.request.urlretrieve(clip_url(clip), video)
        for i, bgr in read_frames(video, every_seconds):
            name = f"{clip}.{i:05d}.jpg"
            cv2.imwrite(str(out_dir / name), bgr)
            size = {"file_name": name, "width": bgr.shape[1], "height": bgr.shape[0]}
            frames.append(size | labeler(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    return frames


def label(config: str | Path, data_root: str | Path, labeler=None) -> Path:
    """Label every clip in the config and return the dataset folder."""
    cfg = yaml.safe_load(Path(config).read_text())
    check_clips(cfg["clips"])
    out = Path(data_root) / cfg["output"]
    done_dir = out / "clips"  # one file per finished clip, so a disconnect loses one clip at most
    done_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = out / "config.json"
    if cfg_file.exists() and json.loads(cfg_file.read_text()) != cfg:
        raise ValueError(f"{out} was made with other settings: use a new `output`")
    cfg_file.write_text(json.dumps(cfg, indent=2) + "\n")

    for split, clips in cfg["clips"].items():
        (out / split).mkdir(exist_ok=True)
        frames = []
        for clip in clips:
            done = done_dir / f"{clip}.json"
            if not done.exists():
                labeler = labeler or Sam3Labeler(cfg)
                found = label_clip(clip, labeler, out / split, cfg["every_seconds"])
                done.write_text(json.dumps(found))
            clip_frames = json.loads(done.read_text())
            boxes = sum(len(f["boxes"]) for f in clip_frames)
            print(f"{split} {clip}: {len(clip_frames)} frames, {boxes} boxes", flush=True)
            frames += clip_frames
        ann = to_coco(frames, cfg["classes"])
        (out / split / "_annotations.coco.json").write_text(json.dumps(ann))
    return out


def preview(dataset_dir: str | Path, split: str = "train", n: int = 8) -> list[np.ndarray]:
    """n evenly spaced labeled frames (RGB) with their boxes drawn, to check the labels by eye."""
    import cv2

    folder = Path(dataset_dir) / split
    coco = json.loads((folder / "_annotations.coco.json").read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    out = []
    for image in coco["images"][:: max(len(coco["images"]) // n, 1)][:n]:
        bgr = cv2.imread(str(folder / image["file_name"]))
        for a in (a for a in coco["annotations"] if a["image_id"] == image["id"]):
            x, y, w, h = map(round, a["bbox"])
            color = (0, 200, 0) if names[a["category_id"]] == "person" else (0, 0, 255)
            cv2.rectangle(bgr, (x, y), (x + w, y + h), color, 3)
            text = f"{names[a['category_id']]} {a['score']:.2f}"
            cv2.putText(bgr, text, (x, max(y - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return out
