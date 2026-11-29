"""The frozen action-classifier interface: track window -> per-class probabilities.

In the pipeline the keypoints come straight from tracks.jsonl (`Track.kpts`, written by Team 1 with
the same RTMPose model we train on), so this needs no pixels.

    model = ActionModel.load("best.pt")
    actions = score_tracks(frames, model, cfg)   # {person_id: [(t, {class: prob}), ...]}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from behavior.actions.stgcn import build_model
from behavior.actions.windows import PoseWindow, encode
from behavior.ownership.nearest_person import foot, px_per_m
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
        model = build_model(ckpt["config"]["model"], len(ckpt["classes"]))
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, ckpt["classes"], ckpt["config"], device)

    @torch.no_grad()
    def __call__(self, window: PoseWindow) -> dict[str, float]:
        dc = self.cfg["data"]
        x = encode(window, dc["frames"], dc["min_keypoint_conf"], use_object=dc["object_nodes"])
        x = torch.from_numpy(x)[None]
        p = torch.softmax(self.model(x.to(self.device)), dim=1)[0].cpu().numpy()
        return {c: round(float(v), 4) for c, v in zip(self.classes, p, strict=True)}


def _nearest_object(frame_objs: dict, person_box, max_m: float, person_height_m: float):
    best, best_d = None, max_m
    for tr in frame_objs.values():
        d = float(np.linalg.norm(foot(tr.bbox) - foot(person_box))) / px_per_m(
            person_box, person_height_m
        )
        if d <= best_d:
            best, best_d = tr.bbox, d
    return best


def score_tracks(
    frames: list[TracksFrame], model: ActionModel, person_height_m: float = 1.7
) -> ActionScores:
    """Score every person once per `inference.stride_s`, on the last `window_s` seconds of their
    track. The interacting object per frame is the nearest non-person track within
    `max_object_distance_m`."""
    ic = model.cfg["inference"]
    persons: dict[int, list[tuple[float, object, object]]] = {}  # id -> [(t, track, obj box)]
    for fr in frames:
        objs = {t.track_id: t for t in fr.tracks if t.cls != "person"}
        for tr in fr.tracks:
            if tr.cls == "person":
                ob = _nearest_object(objs, tr.bbox, ic["max_object_distance_m"], person_height_m)
                persons.setdefault(tr.track_id, []).append((fr.t, tr, ob))

    out: ActionScores = {}
    for pid, seq in persons.items():
        next_t = seq[0][0] + ic["window_s"]
        for i, (t, _, _) in enumerate(seq):
            if t < next_t and i != len(seq) - 1:
                continue
            win = [s for s in seq[: i + 1] if s[0] > t - ic["window_s"]]
            have = [s for s in win if s[1].kpts is not None]
            if len(have) >= ic["min_pose_frames"]:
                w = PoseWindow(
                    kpts=np.array([s[1].kpts for s in have], dtype=np.float32),
                    person_boxes=np.array([s[1].bbox for s in have], dtype=np.float32),
                    object_boxes=np.array(
                        [s[2] if s[2] is not None else [np.nan] * 4 for s in have], dtype=np.float32
                    ),
                )
                out.setdefault(pid, []).append((t, model(w)))
            next_t = t + ic["stride_s"]
    return out
