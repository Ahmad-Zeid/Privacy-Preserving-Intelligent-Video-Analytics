"""The frozen action-classifier interface: track window -> per-class probabilities.

In the pipeline the keypoints come straight from tracks.jsonl (`Track.kpts`, written by Team 1 with
the same RTMPose model we train on), so this needs no pixels. Windows are built by the same
`windows.build_window` as in training: a fixed grid of `data.frames` points at `data.fps` from real
timestamps (dropped frames stay as gaps), and, for the Pose + Object model, the nearest non-person
track as the object (label-free; no object -> empty nodes).

    model = ActionModel.load("best.pt")
    actions = score_tracks(frames, model)   # {person_id: [(t_end, {class: prob}), ...]}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from behavior.actions.stgcn import build_model
from behavior.actions.windows import PoseWindow, build_window, encode, window_seconds
from contracts.schemas import TracksFrame

ActionScores = dict[int, list[tuple[float, dict[str, float]]]]


class ActionModel:
    def __init__(self, model: torch.nn.Module, classes: list[str], cfg: dict, device: str = "cpu"):
        self.model, self.classes, self.cfg, self.device = (
            model.eval().to(device),
            classes,
            cfg,
            device,
        )

    @classmethod
    def load(cls, checkpoint: str | Path, device: str = "cpu") -> ActionModel:
        ckpt = torch.load(checkpoint, map_location=device)
        model = build_model(ckpt["config"], len(ckpt["classes"]))
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, ckpt["classes"], ckpt["config"], device)

    @torch.no_grad()
    def __call__(self, window: PoseWindow) -> dict[str, float]:
        dc = self.cfg["data"]
        x = torch.from_numpy(encode(window, dc["min_keypoint_conf"], dc["object_nodes"]))[None]
        p = torch.softmax(self.model(x.to(self.device)), dim=1)[0].cpu().numpy()
        return {c: round(float(v), 4) for c, v in zip(self.classes, p, strict=True)}


def person_sequences(frames: list[TracksFrame]) -> dict[int, dict[str, np.ndarray]]:
    """Per person track: times (N,), kpts (N, 17, 3) NaN where tracks.jsonl has none, boxes (N, 4),
    and object_candidates (N, K, 4) = every non-person track box in that frame (NaN-padded)."""
    seqs: dict[int, dict[str, list]] = {}
    for fr in frames:
        objs = [t.bbox for t in fr.tracks if t.cls != "person"]
        for tr in fr.tracks:
            if tr.cls != "person":
                continue
            s = seqs.setdefault(tr.track_id, {"times": [], "kpts": [], "boxes": [], "objs": []})
            s["times"].append(fr.t)
            s["kpts"].append(tr.kpts if tr.kpts is not None else np.full((17, 3), np.nan))
            s["boxes"].append(tr.bbox)
            s["objs"].append(objs)
    out = {}
    for pid, s in seqs.items():
        k = max([len(o) for o in s["objs"]] + [1])
        cand = np.full((len(s["objs"]), k, 4), np.nan, np.float32)
        for i, o in enumerate(s["objs"]):
            if o:
                cand[i, : len(o)] = np.asarray(o, dtype=np.float32)
        out[pid] = {
            "times": np.asarray(s["times"], dtype=float),
            "kpts": np.asarray(s["kpts"], dtype=np.float32),
            "boxes": np.asarray(s["boxes"], dtype=np.float32),
            "objs": cand,
        }
    return out


def score_tracks(frames: list[TracksFrame], model: ActionModel) -> ActionScores:
    """Score every person once per `inference.stride_s` (and at the end of their track), each time
    on the window ending there. Windows with fewer than `min_pose_frames` grid points with
    keypoints are skipped."""
    dc, ic = model.cfg["data"], model.cfg["inference"]
    out: ActionScores = {}
    for pid, s in person_sequences(frames).items():
        t0, t1 = s["times"][0], s["times"][-1]
        ends = list(np.arange(min(t0 + window_seconds(dc), t1), t1, ic["stride_s"])) + [t1]
        for t_end in ends:
            w = build_window(s["times"], s["kpts"], s["boxes"], s["objs"], float(t_end), dc)
            if w.pose_frames() >= ic["min_pose_frames"]:
                out.setdefault(pid, []).append((round(float(t_end), 3), model(w)))
    return out
