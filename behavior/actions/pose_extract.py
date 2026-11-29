"""MEVA track windows -> RTMPose keypoints, one .npz per sample (run once on Colab/Kaggle).

python -m behavior.actions.pose_extract MANIFEST --data-root $DATA_ROOT --out-dir $DATA_ROOT/poses

MANIFEST is a JSON Lines file, one track-centred sample per line (P2's clip dataset writes it):

    {"sample_id": "2018-03-07.17-05-00...-person_picks_up_object-0042",
     "video": "meva/<relative path to the clip>.avi",   # under --data-root
     "split": "train" | "val" | "test",
     "label": "pick_up",                                # a class from configs/actions/stgcn.yaml
     "frames": [3120, 3123, ...],                       # frame indices, ~10 fps
     "person_boxes": [[x1, y1, x2, y2], ...],           # MEVA ground-truth actor box per frame
     "object_boxes": [[x1, y1, x2, y2] | null, ...]}    # the activity's object, null if none

Pose runs on the raw MEVA frame with the GT person box, using the same RTMPose model and input
size as Team 1 (configs/perception.yaml `privacy`), so training keypoints match the `kpts` in
tracks.jsonl at test time. Only keypoints and boxes are saved, never pixels. Existing .npz files
are skipped, so a dead Colab session resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml

CONFIGS = Path(__file__).resolve().parents[2] / "configs"

# frame (H, W, 3 BGR), person box [x1, y1, x2, y2] -> (17, 3) [x, y, score]
PoseFn = Callable[[np.ndarray, list[float]], np.ndarray]


def rtmpose_fn(
    perception_cfg_path: Path = CONFIGS / "perception.yaml", device: str = "cpu"
) -> PoseFn:
    from rtmlib import RTMPose

    cfg = yaml.safe_load(perception_cfg_path.read_text())["privacy"]
    model = RTMPose(
        cfg["pose_model"],
        model_input_size=tuple(cfg["pose_input_size"]),
        backend="onnxruntime",
        device=device,
    )

    def pose(frame: np.ndarray, box: list[float]) -> np.ndarray:
        kpts, scores = model(frame, bboxes=[box])
        return np.concatenate([kpts[0], scores[0][:, None]], axis=1).astype(np.float32)

    return pose


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        n = len(r["frames"])
        if len(r["person_boxes"]) != n or len(r["object_boxes"]) != n:
            raise ValueError(
                f"{r['sample_id']}: frames, person_boxes, object_boxes differ in length"
            )
    return rows


def _boxes(rows: list) -> np.ndarray:
    return np.array([b if b is not None else [np.nan] * 4 for b in rows], dtype=np.float32)


def extract(
    manifest: str | Path, data_root: str | Path, out_dir: str | Path, pose_fn: PoseFn | None = None
) -> int:
    """Write <out_dir>/<sample_id>.npz for every sample not done yet; returns how many were written.

    Each .npz holds kpts (T, 17, 3), person_boxes (T, 4), object_boxes (T, 4), frames (T,), and the
    sample's label and split.
    """
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in read_manifest(manifest) if not (out_dir / f"{r['sample_id']}.npz").exists()]
    pose_fn = pose_fn or rtmpose_fn()
    by_video: dict[str, list[dict]] = defaultdict(list)
    for r in todo:
        by_video[r["video"]].append(r)

    written = 0
    for video, rows in by_video.items():
        wanted = {f for r in rows for f in r["frames"]}
        cap = cv2.VideoCapture(str(Path(data_root) / video))
        if not cap.isOpened():
            raise FileNotFoundError(Path(data_root) / video)
        frames: dict[int, np.ndarray] = {}
        first, last = min(wanted), max(wanted)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for f in range(first, last + 1):  # read sequentially: seeking every frame is slow
            ok, img = cap.read()
            if not ok:
                break
            if f in wanted:
                frames[f] = img
        cap.release()

        for r in rows:
            pb = _boxes(r["person_boxes"])
            kpts = np.full((len(r["frames"]), 17, 3), np.nan, np.float32)
            for i, f in enumerate(r["frames"]):
                if f in frames and np.isfinite(pb[i]).all():
                    kpts[i] = pose_fn(frames[f], pb[i].tolist())
            np.savez_compressed(
                out_dir / f"{r['sample_id']}.npz",
                kpts=kpts,
                person_boxes=pb,
                object_boxes=_boxes(r["object_boxes"]),
                frames=np.asarray(r["frames"]),
                label=r["label"],
                split=r["split"],
            )
            written += 1
        frames.clear()
    return written


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cpu", help="cpu or cuda (onnxruntime-gpu)")
    a = p.parse_args(argv)
    n = extract(a.manifest, a.data_root, a.out_dir, rtmpose_fn(device=a.device))
    print(f"wrote {n} pose files -> {a.out_dir}")


if __name__ == "__main__":
    main()
