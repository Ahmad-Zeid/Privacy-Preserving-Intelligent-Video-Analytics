"""P2 runtime RGB action scores: tracks.jsonl + head-blurred video -> per-person probabilities.

    python -m behavior.actions.rgb_scores --video VIDEO --tracks tracks.jsonl \\
        --checkpoint best.pt --out rgb_scores.jsonl

The RGB counterpart of `behavior.actions.predict.score_tracks`, for late fusion in the pipeline
(`behavior.run --rgb-scores`, `fusion.fuse_action_scores`). Same time grid as the keypoint model,
read from the same config (`configs/actions/stgcn_pose.yaml`): every person track is scored once per
`inference.stride_s` and at the end of the track, each time on the window of `data.frames` points
at `data.fps` that ends there; `t` is that window end. Windows with fewer than
`inference.min_pose_frames` grid points where the person has a box are skipped.

Each window is preprocessed as P2's training clips were (data/scripts/extract_clips.py and
mvit_train.py): union of the person's boxes over the window plus 20% padding, resized to 224x224,
every 2nd grid point (16 frames), Team 1's crop-level head blur when the checkpoint was trained with
it, Kinetics normalisation. Give the head-blurred video the pipeline writes: the crop blur then adds
blur on top, so the model never sees more of a face than in training.

Output: one JSON line per scored window, {"track_id", "t", "probs": {class: p}}, written with
`fusion.write_action_scores`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from behavior.actions.fusion import write_action_scores
from behavior.actions.mvit_train import CLASSES, MEAN, STD, STEP, blur_crop_head, build_model
from behavior.actions.windows import window_seconds
from contracts.validate import iter_records

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "actions" / "stgcn_pose.yaml"
PAD = 0.2  # same padding as the training clips (extract_clips.py PAD)
SIZE = 224


def person_tracks(frames) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per person track: times (N,) and boxes (N, 4) as x1, y1, x2, y2, sorted by time."""
    seqs: dict[int, tuple[list, list]] = {}
    for fr in frames:
        for tr in fr.tracks:
            if tr.cls == "person":
                t, b = seqs.setdefault(int(tr.track_id), ([], []))
                t.append(float(fr.t))
                b.append([float(v) for v in tr.bbox])
    out = {}
    for pid, (t, b) in seqs.items():
        order = np.argsort(t, kind="stable")
        out[pid] = (np.asarray(t, float)[order], np.asarray(b, float)[order])
    return out


def plan_windows(times, boxes, dc: dict, ic: dict):
    """(t_end, grid times, box or None per grid point) for every window, as predict.py scores."""
    n, fps = int(dc["frames"]), float(dc["fps"])
    t0, t1 = float(times[0]), float(times[-1])
    ends = list(np.arange(min(t0 + window_seconds(dc), t1), t1, ic["stride_s"])) + [t1]
    offsets = (n - 1 - np.arange(n)) / fps
    for t_end in ends:
        grid = float(t_end) - offsets
        j = np.clip(np.searchsorted(times, grid), 1, len(times) - 1) if len(times) > 1 else None
        if j is None:
            near = np.zeros(n, int)
        else:
            left = j - 1
            near = np.where(np.abs(times[left] - grid) <= np.abs(times[j] - grid), left, j)
        ok = np.abs(times[near] - grid) <= 0.5 / fps
        if ok.sum() < ic["min_pose_frames"]:
            continue
        grid_boxes = [boxes[k] if o else None for k, o in zip(near, ok, strict=True)]
        yield round(float(t_end), 3), grid, grid_boxes


def crop_box(grid_boxes, width: int, height: int, pad: float = PAD):
    """Union of the window's boxes + padding, clipped to the frame (as extract_clips.crop_box)."""
    valid = [b for b in grid_boxes if b is not None]
    x1, y1 = min(b[0] for b in valid), min(b[1] for b in valid)
    x2, y2 = max(b[2] for b in valid), max(b[3] for b in valid)
    pw, ph = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1, y1 = max(0, int(x1) - pw), max(0, int(y1) - ph)
    x2, y2 = min(width, int(x2) + pw), min(height, int(y2) + ph)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0, 0, width, height
    return x1, y1, x2, y2


def to_tensor(crops: list[np.ndarray], blur: bool) -> torch.Tensor:
    """16 RGB 224x224 crops -> [C, T, H, W], as mvit_train.Clips in evaluation."""
    if blur:
        crops = [blur_crop_head(c) for c in crops]
    x = torch.from_numpy(np.stack(crops)).float().div(255.0)
    return ((x - MEAN) / STD).permute(3, 0, 1, 2)


@torch.no_grad()
def score_video(video: Path, frames, model, blur: bool, dc: dict, ic: dict, batch: int = 16):
    """{track_id: [(t_end, {class: p}), ...]} for one video, reading it once."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    vfps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    device = next(model.parameters()).device

    windows, need = [], {}  # need: video frame index -> [(window, slot)]
    for pid, (times, boxes) in person_tracks(frames).items():
        for t_end, grid, gb in plan_windows(times, boxes, dc, ic):
            w = {"pid": pid, "t": t_end, "box": crop_box(gb, width, height), "crops": {}}
            windows.append(w)
            for slot, g in enumerate(grid[::STEP]):
                need.setdefault(max(0, round(g * vfps)), []).append((w, slot))

    scores: dict[int, list] = {}
    pending: list[dict] = []
    n_slots = -(-int(dc["frames"]) // STEP)

    def flush():
        x = torch.stack([to_tensor([w["crops"][s] for s in range(n_slots)], blur) for w in pending])
        probs = torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
        for w, p in zip(pending, probs, strict=True):
            scores.setdefault(w["pid"], []).append(
                (w["t"], {c: round(float(v), 4) for c, v in zip(CLASSES, p, strict=True)})
            )
        pending.clear()

    last = max(need) if need else -1
    f, frame = 0, None
    while f <= last:
        ok, img = cap.read()
        if ok:
            frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if frame is None:
            break
        for w, slot in need.get(f, ()):
            x1, y1, x2, y2 = w["box"]
            crop = cv2.resize(frame[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            w["crops"][slot] = crop
            if len(w["crops"]) == n_slots:
                pending.append(w)
                if len(pending) >= batch:
                    flush()
        f += 1
    cap.release()
    for w in windows:  # past the end of the video: repeat the last crop, as training pads clips
        if 0 < len(w["crops"]) < n_slots:
            have = max(w["crops"])
            for s in range(have + 1, n_slots):
                w["crops"][s] = w["crops"][have]
            pending.append(w)
    if pending:
        flush()
    for seq in scores.values():
        seq.sort(key=lambda x: x[0])
    return scores


def load_model(checkpoint: Path, device: str):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if list(ckpt["classes"]) != CLASSES:
        raise SystemExit("checkpoint was trained with a different class list")
    model = build_model(False)
    model.load_state_dict(ckpt["model"])
    return model.eval().to(device), ckpt["config"]["blur"] == "team1"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--video", type=Path, required=True, help="the clip, head-blurred")
    p.add_argument("--tracks", type=Path, required=True, help="Team 1's tracks.jsonl for that clip")
    p.add_argument("--checkpoint", type=Path, required=True, help="P2's best.pt")
    p.add_argument("--out", type=Path, required=True, help="rgb_scores.jsonl to write")
    p.add_argument("--config", type=Path, default=CONFIG, help="time grid (data, inference)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    model, blur = load_model(a.checkpoint, a.device)
    frames = list(iter_records("tracks", a.tracks))
    scores = score_video(a.video, frames, model, blur, cfg["data"], cfg["inference"], a.batch_size)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_action_scores(scores, a.out)
    n = sum(len(v) for v in scores.values())
    print(f"{n} windows scored for {len(scores)} persons (blur={blur}) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
