"""Training data for the learned ownership models: one episode per object.

An episode is every frame in which the object is in tracks.jsonl. Its columns are the people seen
next to it in at least one of those frames. For each frame t and column p:
- x[t, p]: the model inputs of behavior/ownership/pair_inputs.py (the rules' pair features,
  clipped, plus the learned-only extras when enabled); zero where the person is not in the frame
- vis[t, p]: the person is in the frame
- gap[t, p]: seconds since the person was last in a frame with the object (0 when visible)
- seen[t, p]: the person has been in a frame with the object by time t (a possible owner)
- y[t, p]: 1 for the right answer(s); `labeled[t]` says whether frame t has a label. A labeled
  frame with no 1 means "no owner yet".

Two sources:
- Synthetic scenes (behavior/ownership/synthetic.py): every frame is labeled with the true owner.
  If the true owner has not been seen with the object yet, the frame is left unlabeled.
- MEVA pairs (behavior/ownership/meva_pairs.py): one episode per (activity, object), from
  `meva_context_s` before the activity to its end, labeled 1 for the activity's people at the
  last frame with the object (`data.meva_label: last`) or at every frame of the activity's second
  half (`second_half`: more real supervision). MEVA says who interacted with the object, not who
  owns it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from behavior.ownership.pair_inputs import PairInputs, clip_features, n_features  # noqa: F401
from contracts.schemas import OwnershipFrame, TracksFrame


@dataclass
class Episode:
    video_id: str
    object_id: int
    person_ids: list[int]
    t: np.ndarray  # [T] seconds
    x: np.ndarray  # [T, P, F] float32
    vis: np.ndarray  # [T, P] bool
    gap: np.ndarray  # [T, P] float32
    seen: np.ndarray  # [T, P] bool
    y: np.ndarray  # [T, P] float32
    labeled: np.ndarray  # [T] bool


def video_pair_features(frames: list[TracksFrame], rules_cfg: dict, cfg: dict) -> dict:
    """object id -> list of (frame index, t, {person id: model input}), in time order.
    `cfg` = learned.yaml (features_clip, extra_features)."""
    inputs = PairInputs(rules_cfg, cfg)
    per_object = defaultdict(list)
    for i, fr in enumerate(frames):
        persons, objects, _, x = inputs(fr)
        for oid in objects:
            per_object[oid].append((i, fr.t, {pid: x[(oid, pid)] for pid in persons}))
    return per_object


def _episode(
    video_id: str, oid: int, rows: list, targets: dict[int, set[int] | None], n_features: int = 7
) -> Episode:
    """rows: (frame index, t, {pid: features}); targets: frame index -> right answers (None = no
    label). Targets naming a person not seen with the object by then leave the frame unlabeled."""
    pids = sorted({p for _, _, r in rows for p in r})
    col = {p: j for j, p in enumerate(pids)}
    n_t, n_p = len(rows), len(pids)
    n_f = len(next((v for _, _, r in rows for v in r.values()), [0] * n_features))
    x = np.zeros((n_t, n_p, n_f), np.float32)
    vis = np.zeros((n_t, n_p), bool)
    gap = np.zeros((n_t, n_p), np.float32)
    seen = np.zeros((n_t, n_p), bool)
    y = np.zeros((n_t, n_p), np.float32)
    labeled = np.zeros(n_t, bool)
    last = np.full(n_p, np.nan)
    ts = np.array([t for _, t, _ in rows], np.float64)
    for k, (i, t, r) in enumerate(rows):
        for p, v in r.items():
            x[k, col[p]] = v
            vis[k, col[p]] = True
            last[col[p]] = t
        seen[k] = ~np.isnan(last)
        gap[k] = np.where(seen[k], t - np.nan_to_num(last), 0.0)
        want = targets.get(i)
        if want is None:
            continue
        if all(p in col and seen[k, col[p]] for p in want):
            labeled[k] = True
            for p in want:
                y[k, col[p]] = 1.0
    return Episode(video_id, oid, pids, ts, x, vis, gap, seen, y, labeled)


def synthetic_episodes(
    frames: list[TracksFrame], truth: list[OwnershipFrame], rules_cfg: dict, cfg: dict
) -> list[Episode]:
    """Episodes of one synthetic scene, labeled on every frame with the true owner."""
    owner_at = {}  # (frame index, object id) -> true owner (None = no owner)
    for i, tf in enumerate(truth):
        for o in tf.objects:
            owner_at[(i, o.object_track_id)] = o.owner_track_id
    out = []
    for oid, rows in video_pair_features(frames, rules_cfg, cfg).items():
        targets = {}
        for i, _, _ in rows:
            if (i, oid) in owner_at:
                owner = owner_at[(i, oid)]
                targets[i] = set() if owner is None else {owner}
        out.append(_episode(frames[0].video_id, oid, rows, targets, n_features(cfg)))
    return out


def meva_episodes(
    frames: list[TracksFrame], pairs: list[dict], rules_cfg: dict, cfg: dict
) -> list[Episode]:
    """Episodes of one MEVA clip: one per (activity, object), labeled per `data.meva_label`."""
    context_s, how = cfg["data"]["meva_context_s"], cfg["data"].get("meva_label", "last")
    if how not in ("last", "second_half"):
        raise ValueError(f"data.meva_label must be last or second_half, not {how!r}")
    per_object = video_pair_features(frames, rules_cfg, cfg)
    groups: dict[tuple, dict] = {}
    for p in pairs:
        g = groups.setdefault((p["act_id"], p["object_id"]), {**p, "persons": set()})
        g["persons"].add(p["person_id"])
    out = []
    for (_, oid), g in sorted(groups.items()):
        rows = [r for r in per_object.get(oid, [])
                if g["t_start"] - context_s <= r[1] <= g["t_end"]]  # fmt: skip
        if not rows:
            continue
        targets = {rows[-1][0]: g["persons"]}
        if how == "second_half":
            mid = (g["t_start"] + g["t_end"]) / 2
            targets |= {i: g["persons"] for i, t, _ in rows if t >= mid}
        out.append(_episode(frames[0].video_id, oid, rows, targets, n_features(cfg)))
    return out


def save(episodes: list[Episode], path: Path, meta: dict) -> None:
    """All episodes in one .npz (arrays concatenated along time, with offsets)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lens = np.array([len(e.t) for e in episodes])
    n_p = np.array([len(e.person_ids) for e in episodes])
    p_max = int(n_p.max(initial=1))

    def cat(name, fill=0):
        parts = []
        for e in episodes:
            a = getattr(e, name)
            if a.ndim >= 2:
                pad = [(0, 0), (0, p_max - a.shape[1])] + [(0, 0)] * (a.ndim - 2)
                a = np.pad(a, pad, constant_values=fill)
            parts.append(a)
        return np.concatenate(parts) if parts else np.zeros(0)

    np.savez_compressed(
        path, lens=lens, n_p=n_p, t=cat("t"), x=cat("x"), vis=cat("vis"), gap=cat("gap"),
        seen=cat("seen"), y=cat("y"), labeled=cat("labeled"),
        object_id=np.array([e.object_id for e in episodes]),
        video_id=np.array([e.video_id for e in episodes]),
        person_ids=np.array(json.dumps([e.person_ids for e in episodes])),
        meta=np.array(json.dumps(meta)),
    )  # fmt: skip


def load(path: Path) -> tuple[list[Episode], dict]:
    with np.load(path) as f:  # read each array once: every f[key] decompresses it again
        d = {k: f[k] for k in f.files}
    person_ids = json.loads(str(d["person_ids"]))
    out, start = [], 0
    for k, (n, n_p) in enumerate(zip(d["lens"], d["n_p"], strict=True)):
        s = slice(start, start + n)
        out.append(Episode(
            str(d["video_id"][k]), int(d["object_id"][k]), person_ids[k], d["t"][s],
            d["x"][s, :n_p], d["vis"][s, :n_p], d["gap"][s, :n_p], d["seen"][s, :n_p],
            d["y"][s, :n_p], d["labeled"][s],
        ))  # fmt: skip
        start += n
    return out, json.loads(str(d["meta"]))
