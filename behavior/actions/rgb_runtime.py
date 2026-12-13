"""P2's RGB model on Team 1's person tracks: per-person action scores for in-pipeline fusion.

P2 trained and scored MViTv2-S (heads blurred) on clips cut around MEVA's labelled boxes
(`data/scripts/extract_clips.py`, `behavior/actions/mvit_train.py`). This scores the same model on
any tracks.jsonl, so `behavior.run --rgb-scores` can fuse it with the keypoint model at the frozen
weight. Nothing is trained or tuned here.

Window: the keypoint model's (configs/actions/stgcn_pose.yaml): for each person, once per
`inference.stride_s` and at the end of the track, the `data.frames` grid points at `data.fps` ending
there; the same end times as `predict.score_tracks`, so each RGB score pairs with a keypoint score.
Clip: P2's evaluation clip, built the same way as hers:
- crop = union of the person's boxes in the window + `crop_pad` per side, clipped to the frame
  (`extract_clips.crop_box`); every grid frame cropped there, resized to `size` x `size`
  (INTER_AREA) - the grid frames are video frames whether or not the person was boxed in them, as
  in her clips;
- every `mvit_train.STEP`-th grid frame (16 of 32), Team 1's crop-level head blur on each
  (`mvit_train.blur_crop_head`), Kinetics normalisation (`mvit_train.MEAN/STD`), her model.
One difference: her clips went through an mp4 encode before scoring; these crops do not.
`parity` measures what that changes on val windows (her saved `val_probs.npz`).

The video is decoded once; a window is scored as soon as its last frame has passed, so memory
holds only the windows in progress.

    python -m behavior.actions.rgb_runtime TRACKS.jsonl --video V.avi --checkpoint best.pt \
        --out rgb_scores.jsonl
    python -m behavior.actions.rgb_runtime --parity MANIFEST.jsonl --video V.avi \
        --checkpoint best.pt --val-probs val_probs.npz --out parity.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from behavior.actions import mvit_train as p2
from behavior.actions.predict import person_sequences
from behavior.actions.windows import window_seconds

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def load_cfg() -> tuple[dict, dict]:
    rgb = yaml.safe_load((CONFIGS / "actions" / "rgb_runtime.yaml").read_text(encoding="utf-8"))
    kp = yaml.safe_load((CONFIGS / "actions" / "stgcn_pose.yaml").read_text(encoding="utf-8"))
    return rgb, kp


def crop_box(boxes, width: int, height: int, pad: float) -> tuple[int, int, int, int]:
    """extract_clips.crop_box: union of the valid boxes + `pad` per side, clipped; whole frame if
    there is no box or the crop is degenerate."""
    valid = [b for b in boxes if b is not None]
    if not valid:
        return 0, 0, width, height
    x1, y1 = min(b[0] for b in valid), min(b[1] for b in valid)
    x2, y2 = max(b[2] for b in valid), max(b[3] for b in valid)
    pw, ph = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1, y1 = max(0, int(x1) - pw), max(0, int(y1) - ph)
    x2, y2 = min(width, int(x2) + pw), min(height, int(y2) + ph)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0, 0, width, height
    return x1, y1, x2, y2


def clip_tensor(crops: list[np.ndarray], blur: str):
    """P2's eval transform for one window: `crops` = the GRID RGB crops (size x size), in order."""
    import torch

    picked = [crops[j] for j in p2.pick_window(len(crops), False, None)]
    if blur == "team1":
        picked = [p2.blur_crop_head(f) for f in picked]
    x = torch.from_numpy(np.ascontiguousarray(np.stack(picked))).float().div(255.0)
    x = (x - p2.MEAN) / p2.STD
    return x.permute(3, 0, 1, 2)  # [C, T, H, W]


def centred_grid(frames: list[int]) -> list[int]:
    """The GRID frames P2's evaluation reads from a clip of `frames`: the centred GRID, or all of
    them with the last one repeated when the clip is shorter (`mvit_train.pick_window`)."""
    n, g = len(frames), p2.GRID
    if n >= g:
        start = (n - g) // 2
        return list(frames[start : start + g])
    return list(frames) + [frames[-1]] * (g - n)


@dataclass
class Window:
    key: tuple  # (track_id, t_end) or (sample_id,)
    frames: list[int]  # video frame index of each grid point
    box: tuple[int, int, int, int]
    crops: dict[int, np.ndarray] = field(default_factory=dict)


def track_windows(frames, rgb_cfg: dict, kp_cfg: dict, width: int, height: int) -> list[Window]:
    """One window per (person, end time) the keypoint model scores, on the same grid."""
    dc, ic = kp_cfg["data"], kp_cfg["inference"]
    times = np.array([f.t for f in frames], dtype=float)
    index = np.array([f.frame for f in frames], dtype=int)
    tol = 0.5 / dc["fps"]
    out = []
    for pid, s in person_sequences(frames).items():
        t0, t1 = s["times"][0], s["times"][-1]
        ends = list(np.arange(min(t0 + window_seconds(dc), t1), t1, ic["stride_s"])) + [t1]
        for t_end in ends:
            t_end = float(t_end)
            grid = t_end - np.arange(dc["frames"])[::-1] / dc["fps"]
            j = np.clip(np.searchsorted(times, grid), 1, len(times) - 1)
            j = np.where(np.abs(times[j - 1] - grid) <= np.abs(times[j] - grid), j - 1, j)
            vid = [int(index[k]) if abs(times[k] - g) <= tol else None
                   for k, g in zip(j, grid, strict=True)]  # fmt: skip
            if any(v is None for v in vid):
                continue  # window reaches before the first or past the last sampled frame
            k = np.clip(np.searchsorted(s["times"], grid), 1, len(s["times"]) - 1)
            k = np.where(np.abs(s["times"][k - 1] - grid) <= np.abs(s["times"][k] - grid), k - 1, k)
            boxed = [tuple(s["boxes"][i]) if abs(s["times"][i] - g) <= tol else None
                     for i, g in zip(k, grid, strict=True)]  # fmt: skip
            if sum(b is not None for b in boxed) < rgb_cfg["min_box_frames"]:
                continue
            box = crop_box(boxed, width, height, rgb_cfg["crop_pad"])
            out.append(Window((pid, round(t_end, 3)), vid, box))
    return out


def stream_scores(video: Path, windows: list[Window], model, rgb_cfg: dict, blur: str, device: str):
    """Decode `video` once; crop each window's frames; score a batch whenever windows complete."""
    import cv2
    import torch

    need: dict[int, list[Window]] = {}
    for w in windows:
        for f in w.frames:
            need.setdefault(f, []).append(w)
    last_frame = {id(w): max(w.frames) for w in windows}
    by_end = sorted(windows, key=lambda w: last_frame[id(w)])
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    size, results, ready, nxt, f = rgb_cfg["size"], {}, [], 0, 0
    final = max(need) if need else -1

    def flush(batch):
        x = torch.stack([clip_tensor([w.crops[g] for g in w.frames], blur) for w in batch])
        with torch.no_grad():
            p = torch.softmax(model(x.to(device)).float(), 1).cpu().numpy()
        for w, row in zip(batch, p, strict=True):
            results[w.key] = row
            w.crops.clear()

    while f <= final:
        ok, frame = cap.read()
        if not ok:
            break
        for w in need.get(f, ()):
            x1, y1, x2, y2 = w.box
            crop = cv2.resize(frame[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)
            w.crops[f] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        while nxt < len(by_end) and last_frame[id(by_end[nxt])] <= f:
            ready.append(by_end[nxt])
            nxt += 1
        while len(ready) >= rgb_cfg["batch_size"]:
            flush(ready[: rgb_cfg["batch_size"]])
            ready = ready[rgb_cfg["batch_size"] :]
        f += 1
    cap.release()
    if ready:
        flush(ready)
    missing = [w.key for w in windows if w.key not in results]
    if missing:
        raise RuntimeError(f"{len(missing)} windows not scored: video ended at frame {f}")
    return results


def load_model(checkpoint: Path, rgb_cfg: dict, device: str = "cpu"):
    import torch

    h = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if rgb_cfg.get("checkpoint_sha256") and h != rgb_cfg["checkpoint_sha256"]:
        raise ValueError(f"{checkpoint}: sha256 {h[:12]}… is not the frozen P2 checkpoint")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if list(ckpt["classes"]) != p2.CLASSES:
        raise ValueError(f"{checkpoint}: classes {ckpt['classes']} are not {p2.CLASSES}")
    model = p2.build_model(False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["config"]["blur"], h


def score_tracks_rgb(tracks: Path, video: Path, checkpoint: Path, out: Path, device: str = "cpu"):
    import cv2

    from contracts.validate import iter_records

    rgb_cfg, kp_cfg = load_cfg()
    frames = list(iter_records("tracks", tracks))
    cap = cv2.VideoCapture(str(video))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    model, blur, h = load_model(checkpoint, rgb_cfg, device)
    windows = track_windows(frames, rgb_cfg, kp_cfg, width, height)
    t0 = time.perf_counter()
    res = stream_scores(video, windows, model, rgb_cfg, blur, device)
    secs = time.perf_counter() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    vid = frames[0].video_id
    with open(out, "w", encoding="utf-8") as f:
        for (pid, t), p in sorted(res.items()):
            probs = {c: round(float(v), 6) for c, v in zip(p2.CLASSES, p, strict=True)}
            f.write(json.dumps({"video_id": vid, "track_id": pid, "t": t, "probs": probs}) + "\n")
    meta = {"tracks": str(tracks), "video": video.name, "checkpoint_sha256": h, "blur": blur,
            "windows": len(windows), "seconds": round(secs, 1), "device": device}  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def score_many(pairs: list[tuple[Path, Path]], checkpoint: Path, out_dir: Path, device: str):
    """score_tracks_rgb for each (tracks.jsonl, video): out_dir/<clip>/rgb_scores.jsonl."""
    done = {}
    for tracks, video in pairs:
        clip = Path(tracks).parent.name
        dest = out_dir / clip / "rgb_scores.jsonl"
        if dest.exists() and dest.with_suffix(".json").exists():
            done[clip] = json.loads(dest.with_suffix(".json").read_text())
            continue
        done[clip] = score_tracks_rgb(Path(tracks), Path(video), checkpoint, dest, device)
        print(clip, done[clip], flush=True)
    return done


def parity(
    manifest: Path, video: Path, checkpoint: Path, val_probs: Path, out: Path, device: str = "cpu"
):
    """Score P2's own val windows of one video through this adapter (MEVA boxes, her frame list)
    and compare with her saved val probabilities for the same sample ids."""
    import cv2

    from behavior.actions.fusion import _load

    rgb_cfg, _ = load_cfg()
    name = video.name
    rows = [json.loads(x) for x in Path(manifest).read_text(encoding="utf-8").splitlines() if x]
    rows = [r for r in rows if r["split"] == "val" and Path(r["video"]).name == name]
    cap = cv2.VideoCapture(str(video))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    windows = []
    for r in rows:
        box = crop_box(r["person_boxes"], width, height, rgb_cfg["crop_pad"])
        windows.append(Window((r["sample_id"],), centred_grid(r["frames"]), box))
    model, blur, h = load_model(checkpoint, rgb_cfg, device)
    res = stream_scores(video, windows, model, rgb_cfg, blur, device)
    ref = _load(val_probs)
    pos = {str(s): i for i, s in enumerate(ref["sample_ids"].tolist())}
    a = np.array([res[(r["sample_id"],)] for r in rows])
    b = np.array([ref["probs"][pos[r["sample_id"]]] for r in rows])
    y = np.array([p2.CLASSES.index(r["label"]) for r in rows])
    rep = {
        "video": name,
        "windows": len(rows),
        "argmax_agreement": float(np.mean(a.argmax(1) == b.argmax(1))),
        "max_abs_prob_diff": float(np.abs(a - b).max()),
        "mean_abs_prob_diff": float(np.abs(a - b).mean()),
        "acc_adapter": float(np.mean(a.argmax(1) == y)),
        "acc_p2_saved": float(np.mean(b.argmax(1) == y)),
        "checkpoint_sha256": h,
    }
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("tracks", type=Path, nargs="?")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--parity", type=Path, help="manifest: compare with P2's val probabilities")
    p.add_argument("--val-probs", type=Path)
    a = p.parse_args(argv)
    if a.parity:
        rep = parity(a.parity, a.video, a.checkpoint, a.val_probs, a.out, a.device)
        print(json.dumps(rep, indent=2))
    else:
        print(json.dumps(score_tracks_rgb(a.tracks, a.video, a.checkpoint, a.out, a.device)))


if __name__ == "__main__":
    main()
