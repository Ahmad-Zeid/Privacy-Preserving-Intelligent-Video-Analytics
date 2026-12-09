"""Synthetic scenes with exact ownership labels, to pretrain and stress-test ownership models.

Each scene is a script on the floor, in metres: people walk in with bags, put them down, leave,
come back, hand them over, or have them taken by someone else (stories in
configs/ownership/synthetic.yaml). A pinhole camera turns the script into what Team 1's tracker
writes: tracks.jsonl with person and bag boxes, 17 COCO keypoints per person, box noise, missed
detections, and a new track ID for someone who comes back after `lost_track_s` (as with re-ID
relinking off). No pixels are rendered, so there are no faces anywhere.

Closer to real tracks (all off in synthetic.yaml, on in synthetic_realistic.yaml, which is laid
over it): per-class miss rates in bursts and false bag boxes (Team 1 finds about a quarter of bag
boxes), bag track IDs that break mid-scene (Team 1 re-links people only), bystanders who linger
next to resting bags and walk in groups, and noisy or missing keypoints (a holding wrist is near
the bag, not exactly on it).

The truth (ownership.jsonl) comes from the script, not from the noisy boxes. For each bag in view:
- owner: the current track ID of the person who owns it. Ownership moves only in a handoff; a bag
  taken by a stranger keeps its owner. An owner who comes back under a new track ID is the owner
  under that ID from the frame it appears.
- state, with the thresholds of configs/indicators.yaml (same meaning as the event engine):
  carried (the owner holds it); abandoned (resting while the owner was out of view or farther than
  abandoned_object.owner_distance_m for abandoned_object.min_duration_s); unattended (owner out of
  view or farther than unattended_object.owner_distance_m); otherwise attended.

python -m behavior.ownership.synthetic --n 200 --seed 0 --out-dir outputs/synthetic/train
writes <out-dir>/<video_id>/tracks.jsonl and true_ownership.jsonl, and <out-dir>/scenes.jsonl
(story, people and track IDs per scene). Use different seeds for training and validation scenes.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from contracts.schemas import ObjectOwnership, OwnershipFrame, Track, TracksFrame

CONFIGS = Path(__file__).resolve().parents[2] / "configs"

# COCO-17 keypoints as (height / body height, sideways offset in metres), person facing the camera.
KPT_TEMPLATE = [
    (0.94, 0.0), (0.95, -0.03), (0.95, 0.03), (0.94, -0.07), (0.94, 0.07),  # nose, eyes, ears
    (0.82, -0.19), (0.82, 0.19), (0.63, -0.22), (0.63, 0.22),  # shoulders, elbows
    (0.48, -0.22), (0.48, 0.22), (0.52, -0.10), (0.52, 0.10),  # wrists, hips
    (0.28, -0.10), (0.28, 0.10), (0.04, -0.10), (0.04, 0.10),  # knees, ankles
]  # fmt: skip
WRIST = 10  # the hand that holds bags (on the +x side, like carried_at_m)


def _at(changes: list, t: float):
    """Value of a [(from_t, value, ...)] timeline at time t; None before the first entry."""
    current = None
    for c in changes:
        if c[0] > t:
            break
        current = c
    return current


@dataclass
class Person:
    height: float
    speed: float
    path: list[tuple[float, float, float]]  # (t, x, z) waypoints, straight lines between them

    def pos(self, t: float) -> np.ndarray | None:
        """Floor point at time t, or None when the person is not in the scene yet / any more."""
        p = np.asarray(self.path)
        if t < p[0, 0] or t > p[-1, 0]:
            return None
        return np.array([np.interp(t, p[:, 0], p[:, 1]), np.interp(t, p[:, 0], p[:, 2])])


@dataclass
class Bag:
    cls: str
    holders: list[tuple]  # (from_t, person index or None = resting, resting floor point)
    owners: list[tuple]  # (from_t, person index)
    touches: list[tuple[float, float, int]] = field(default_factory=list)  # (t0, t1, person)


class Script:
    """Builds one scene: people's paths and each bag's holders and owners over time."""

    def __init__(self, rng: np.random.Generator, cfg: dict):
        self.rng, self.cfg = rng, cfg
        cam = cfg["camera"]
        self.view_scale = cam["image_wh"][0] / 2 / cam["focal_px"]  # half view width per metre
        self.people: list[Person] = []
        self.bags: list[Bag] = []

    def u(self, lo_hi) -> float:
        return float(self.rng.uniform(*lo_hi))

    # ---- places
    def _inside(self, x: float, z: float, margin: float) -> bool:
        d0, d1 = self.cfg["camera"]["depth_m"]
        return d0 + margin <= z <= d1 - margin and abs(x) <= self.view_scale * z - margin

    def edge(self, side: int | None = None) -> np.ndarray:
        """A floor point 1 m outside the left (-1) or right (+1) image border."""
        side = side or int(self.rng.choice([-1, 1]))
        z = self.u(self.cfg["camera"]["depth_m"])
        return np.array([side * (self.view_scale * z + 1.0), z])

    def spot(self, margin: float = 1.0) -> np.ndarray:
        d0, d1 = self.cfg["camera"]["depth_m"]
        z = self.u((d0 + margin, d1 - margin))
        return np.array([self.u((-1, 1)) * (self.view_scale * z - margin), z])

    def near(self, p: np.ndarray, r_lo_hi) -> np.ndarray:
        """A point in view at a random distance in r_lo_hi from p (p itself if none is found)."""
        for _ in range(50):
            a, r = self.u((0, 2 * np.pi)), self.u(r_lo_hi)
            q = p + r * np.array([np.cos(a), np.sin(a)])
            if self._inside(*q, margin=0.5):
                return q
        return p

    # ---- people
    def new_person(self, t: float, start: np.ndarray) -> int:
        pc = self.cfg["people"]
        self.people.append(Person(self.u(pc["height_m"]), self.u(pc["speed_mps"]),
                                  [(t, *start)]))  # fmt: skip
        return len(self.people) - 1

    def now(self, i: int) -> float:
        return self.people[i].path[-1][0]

    def here(self, i: int) -> np.ndarray:
        return np.array(self.people[i].path[-1][1:])

    def walk(self, i: int, to: np.ndarray) -> None:
        dist = float(np.linalg.norm(to - self.here(i)))
        self.people[i].path.append((self.now(i) + max(dist / self.people[i].speed, 0.1), *to))

    def wait(self, i: int, seconds: float) -> None:
        self.people[i].path.append((self.now(i) + seconds, *self.here(i)))

    # ---- bags
    def new_bag(self, owner: int) -> int:
        cls = str(self.rng.choice(sorted(self.cfg["bags"])))
        t = self.now(owner)
        self.bags.append(Bag(cls, holders=[(t, owner, None)], owners=[(t, owner)]))
        return len(self.bags) - 1

    def _touch(self, b: int, *people: int) -> float:
        t = max(self.now(i) for i in people)
        d = self.u(self.cfg["scene"]["touch_s"])
        for i in people:
            self.wait(i, t + d - self.now(i))
            self.bags[b].touches.append((t, t + d, i))
        return t + d

    def put_down(self, b: int, i: int) -> None:
        t = self._touch(b, i)
        rest = self.here(i) + [self.cfg["put_down_offset_m"], 0.0]
        self.bags[b].holders.append((t, None, rest))

    def pick_up(self, b: int, i: int) -> None:
        rest = self.bags[b].holders[-1][2]
        self.walk(i, rest - [self.cfg["put_down_offset_m"], 0.0])
        self.bags[b].holders.append((self._touch(b, i), i, None))

    def hand_over(self, b: int, giver: int, receiver: int) -> float:
        t = self._touch(b, giver, receiver)
        self.bags[b].holders.append((t, receiver, None))
        self.bags[b].owners.append((t, receiver))
        return t

    # ---- stories
    def story(self, kind: str, t0: float) -> dict:
        sc = self.cfg["scene"]
        a = self.new_person(t0, self.edge())
        b = self.new_bag(a)
        info = {"story": kind, "owner": a, "bag": b, "cls": self.bags[b].cls}
        if kind == "carry_through":
            self.walk(a, self.edge())
            return info
        if kind == "handoff":
            self.walk(a, self.spot())
            c = self.new_person(t0 + self.u((0.0, 5.0)), self.edge())
            self.walk(c, self.here(a) + [sc["handoff_distance_m"], 0.0])
            info |= {"receiver": c, "t_transfer": round(self.hand_over(b, a, c), 2)}
            self.walk(a, self.edge())
            self.walk(c, self.edge())
            return info

        self.walk(a, self.spot())
        self.put_down(b, a)
        rest = self.bags[b].holders[-1][2]
        info["t_put_down"] = round(self.now(a), 2)
        if kind == "drop_stay":
            until = self.now(a) + self.u(sc["stay_s"])
            while self.now(a) < until:
                self.walk(a, self.near(rest, (0.3, 1.5)))
                self.wait(a, self.u((1.0, 4.0)))
            self.pick_up(b, a)
        elif kind == "drop_return":
            out = self.edge()
            self.walk(a, out)
            gap = float(self.rng.choice(sc["return_gap_s"]))
            self.wait(a, gap)
            info["away_s"] = gap
            self.pick_up(b, a)
        elif kind == "drop_step_away":
            self.walk(a, self.near(rest, sc["step_away_m"]))
            self.wait(a, self.u(sc["step_away_s"]))
            self.pick_up(b, a)
        elif kind == "taken_by_stranger":
            self.walk(a, self.edge())
            s = self.new_person(self.now(a) + self.u(sc["stranger_delay_s"]), self.edge())
            self.pick_up(b, s)
            self.walk(s, self.edge())
            info["stranger"] = s
            return info
        elif kind != "drop_leave":
            raise ValueError(f"unknown story {kind!r}")
        self.walk(a, self.edge())
        return info

    def _resting(self) -> list[tuple[float, float, np.ndarray]]:
        """(from t, to t, floor point) of every bag while it rests on the floor."""
        end = max(p.path[-1][0] for p in self.people)
        out = []
        for bag in self.bags:
            for k, (t, holder, rest) in enumerate(bag.holders):
                if holder is None:
                    t1 = bag.holders[k + 1][0] if k + 1 < len(bag.holders) else end
                    out.append((t, t1, rest))
        return out

    def bystander(self, t0: float) -> None:
        sc = self.cfg["scene"]
        near_bag = sc.get("bystander_near_bag_prob", 0.0)
        resting = self._resting() if near_bag > 0 and self.rng.random() < near_bag else []
        group = sc.get("bystander_group", [1, 1])
        n = int(self.rng.integers(group[0], group[1] + 1)) if group[1] > 1 else 1
        if resting:  # walk up to a resting bag and stand next to it for a while
            t_a, t_b, rest = resting[int(self.rng.integers(len(resting)))]
            start, goal = self.edge(), self.near(rest, sc["bystander_near_bag_m"])
            i = self.new_person(t0, start)
            arrive = self.u((t_a, max(t_a, t_b - 1.0)))
            travel = float(np.linalg.norm(goal - start)) / self.people[i].speed
            self.people[i].path[0] = (max(arrive - travel, 0.0), *start)
            self.walk(i, goal)
            self.wait(i, self.u(sc["bystander_linger_s"]))
        else:
            i = self.new_person(t0, self.edge())
            self.walk(i, self.spot())
            self.wait(i, self.u(sc.get("bystander_wait_s", (0.0, 5.0))))
        self.walk(i, self.edge())
        for _ in range(n - 1):  # the rest of the group: same path, a step to the side
            off = self.rng.normal(0, 1, 2)
            off *= self.u(sc["group_spacing_m"]) / max(float(np.linalg.norm(off)), 1e-6)
            path = [(t, x + off[0], z + off[1]) for t, x, z in self.people[i].path]
            pc = self.cfg["people"]
            self.people.append(Person(self.u(pc["height_m"]), self.people[i].speed, path))


@dataclass
class Scene:
    video_id: str
    tracks: list[TracksFrame]
    ownership: list[OwnershipFrame]  # the truth
    meta: dict


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path: Path | str | None = None) -> tuple[dict, dict]:
    """(synthetic config, full indicators.yaml). `path`: synthetic.yaml (default) or a file with
    `base: <file>` and settings laid over that file (e.g. synthetic_realistic.yaml); relative
    paths are from the repo root."""
    root = CONFIGS.parent
    path = Path(path) if path else CONFIGS / "ownership" / "synthetic.yaml"
    cfg = yaml.safe_load((path if path.is_absolute() else root / path).read_text())
    if "base" in cfg:
        base, _ = load_config(cfg.pop("base"))
        cfg = _merge(base, cfg)
    return cfg, yaml.safe_load((CONFIGS / "indicators.yaml").read_text())


def generate_scene(
    seed: int, index: int, cfg: dict, indicators: dict,
    stories: list[str] | None = None, n_bystanders: int | None = None,
) -> Scene:  # fmt: skip
    """Scene `index` of `seed`; the same (seed, index) always gives the same scene.
    `stories` / `n_bystanders` fix the scene's content (tests); by default they are drawn."""
    rng = np.random.default_rng([seed, index])
    sc = cfg["scene"]
    script = Script(rng, cfg)
    if stories is None:
        kinds, w = zip(*sc["story_weights"].items(), strict=True)
        n = int(rng.integers(sc["stories"][0], sc["stories"][1] + 1))
        stories = [str(k) for k in rng.choice(kinds, size=n, p=np.array(w) / sum(w))]
    info = [script.story(k, script.u(sc["story_start_s"])) for k in stories]
    end = max(p.path[-1][0] for p in script.people)
    if n_bystanders is None:
        n_bystanders = int(rng.integers(sc["bystanders"][0], sc["bystanders"][1] + 1))
    for _ in range(n_bystanders):
        script.bystander(script.u((0.0, end)))
    video_id = f"syn-{seed}-{index:05d}"
    tracks, truth, ids = _render(script, video_id, cfg, indicators, rng)
    meta = {
        "video_id": video_id, "seed": seed, "index": index,
        "duration_s": round(tracks[-1].t, 2), "stories": info, "track_ids": ids,
    }  # fmt: skip
    return Scene(video_id, tracks, truth, meta)


def _render(script: Script, video_id: str, cfg: dict, indicators: dict, rng: np.random.Generator):
    cam, tr, ind = cfg["camera"], cfg["tracker"], indicators["indicators"]
    (w_img, h_img), f, cam_h, hor = (
        cam["image_wh"],
        cam["focal_px"],
        cam["height_m"],
        cam["horizon_y"],
    )
    near_m = ind["unattended_object"]["owner_distance_m"]
    far_m = ind["abandoned_object"]["owner_distance_m"]
    min_s = ind["abandoned_object"]["min_duration_s"]
    fps = indicators["defaults"]["sample_fps"]

    def project(x, z, h):
        return w_img / 2 + f * x / z, hor + f * (cam_h - h) / z

    def box(x, z, width, bottom, top):
        """Clipped image box of a floor-standing rectangle, or None if (almost) out of view."""
        u1, v2 = project(x - width / 2, z, bottom)
        u2, v1 = project(x + width / 2, z, top)
        u1, u2, v1, v2 = max(u1, 0), min(u2, w_img), max(v1, 0), min(v2, h_img)
        return (u1, v1, u2, v2) if u2 - u1 >= tr["min_box_px"] and v2 > v1 else None

    def noisy(b):
        j = rng.normal(0, tr["box_noise"] * (b[3] - b[1]), 4)
        n = (
            max(b[0] + j[0], 0),
            max(b[1] + j[1], 0),
            min(b[2] + j[2], w_img),
            min(b[3] + j[3], h_img),
        )
        return n if n[2] - n[0] > 1 and n[3] - n[1] > 1 else b

    track_of: dict[tuple[str, int], list] = {}  # entity -> [track id, last seen t, all ids]
    next_id = [1]
    bag_break = tr.get("bag_new_id_per_min", 0.0) / 60 / fps  # per bag and frame

    def track_id(key, t):
        st = track_of.get(key)
        if (
            st is None
            or (t - st[1] > tr["lost_track_s"] and rng.random() < tr["new_id_on_return_prob"])
            or (key[0] == "bag" and bag_break > 0 and rng.random() < bag_break)
        ):
            st = track_of[key] = [next_id[0], t, (st[2] if st else []) + [next_id[0]]]
            next_id[0] += 1
        st[1] = t
        return st[0]

    by_class, burst_s = tr.get("miss_prob_by_class", {}), tr.get("miss_burst_s", 0.0)
    missing: dict[tuple[str, int], bool] = {}

    def missed(key, cls) -> bool:
        """Detector miss this frame. With miss_burst_s, misses come in runs of that mean length
        and still add up to the class's miss rate."""
        p = by_class.get(cls, tr["miss_prob"])
        if burst_s <= 0:
            return rng.random() < p
        run = max(burst_s * fps, 1.0)
        stay = 1 - 1 / run
        enter = min(p / (run * (1 - p)), 1.0) if p < 1 else 1.0
        missing[key] = rng.random() < (stay if missing.get(key) else enter)
        return missing[key]

    false_rate = tr.get("false_bags_per_min", 0.0) / 60 / fps
    false_bags: list[list] = []  # [track id, class, box, until t]

    away_since: dict[int, float] = {}
    end = max(p.path[-1][0] for p in script.people)
    tracks, truth = [], []
    for k in range(int(end * fps) + 1):
        t = round(k / fps, 3)
        pos = [p.pos(t) for p in script.people]
        p_box = [None if q is None else box(q[0], q[1], cfg["people"]["width_m"], 0.0, p.height)
                 for p, q in zip(script.people, pos, strict=True)]  # fmt: skip
        b_geo, b_box = [], []  # bag: (floor point, holder) / image box
        for bag in script.bags:
            ch = _at(bag.holders, t)
            spec = cfg["bags"][bag.cls]
            if ch is None or (ch[1] is not None and pos[ch[1]] is None):
                b_geo.append(None)
                b_box.append(None)
                continue
            if ch[1] is None:
                floor, lift = ch[2], 0.0
            else:
                dx, dz, lift = spec["carried_at_m"]
                floor = pos[ch[1]] + [dx, dz]
            b_geo.append((floor, ch[1]))
            bw, bh = spec["size_m"]
            b_box.append(box(floor[0], floor[1], bw, lift, lift + bh))

        frame_tracks = []
        for i, (p, q, bx) in enumerate(zip(script.people, pos, p_box, strict=True)):
            if bx is None:
                continue
            tid = track_id(("person", i), t)
            if missed(("person", i), "person"):
                continue
            noise = tr["kpt_noise"] * (bx[3] - bx[1])
            kpts = []
            for h_frac, side in KPT_TEMPLATE:
                u, v = project(q[0] + side, q[1], h_frac * p.height)
                kpts.append(
                    [u + rng.normal(0, noise), v + rng.normal(0, noise), rng.uniform(0.5, 1)]
                )
            for j, bag in enumerate(script.bags):  # the hand goes to a bag it touches or carries
                g = b_geo[j]
                holding = g is not None and g[1] == i and cfg["bags"][bag.cls]["held_in_hand"]
                touching = any(t0 <= t <= t1 and pi == i for t0, t1, pi in bag.touches)
                if b_box[j] is not None and (holding or touching):
                    kpts[WRIST][:2] = [(b_box[j][0] + b_box[j][2]) / 2, b_box[j][1]]
                    if tr.get("wrist_noise_m", 0.0) > 0:  # the hand is near the bag, not on it
                        dx, dy = rng.normal(0, tr["wrist_noise_m"] * f / q[1], 2)
                        kpts[WRIST][0] += dx
                        kpts[WRIST][1] += dy
            kp_missing = tr.get("kpt_missing_prob", 0.0)
            if kp_missing > 0 and rng.random() < kp_missing:
                kpts_out = None  # no pose for this person this frame
            else:
                kpts_out = [(round(float(x), 1), round(float(y), 1), round(float(c), 3))
                            for x, y, c in kpts]  # fmt: skip
            frame_tracks.append(Track(track_id=tid, cls="person", bbox=noisy(bx),
                                      score=round(rng.uniform(0.5, 0.99), 3),
                                      kpts=kpts_out))  # fmt: skip

        objects = []
        for j, (bag, g, bx) in enumerate(zip(script.bags, b_geo, b_box, strict=True)):
            if g is None:
                away_since.pop(j, None)
                continue
            floor, holder = g
            owner = _at(bag.owners, t)[1]
            seen = p_box[owner] is not None
            dist = float(np.linalg.norm(pos[owner] - floor)) if seen else np.inf
            if holder is None and dist > far_m:
                away_since.setdefault(j, t)
            else:
                away_since.pop(j, None)
            if bx is None:
                continue
            tid = track_id(("bag", j), t)
            if not missed(("bag", j), bag.cls):
                frame_tracks.append(Track(track_id=tid, cls=bag.cls, bbox=noisy(bx),
                                          score=round(rng.uniform(0.5, 0.99), 3)))  # fmt: skip
            if holder == owner:
                state = "carried"
            elif j in away_since and t - away_since[j] >= min_s - 1e-6:
                state = "abandoned"
            else:
                state = "unattended" if dist > near_m else "attended"
            owner_id = track_of[("person", owner)][0] if ("person", owner) in track_of else None
            objects.append(ObjectOwnership(
                object_track_id=tid, owner_track_id=owner_id, owner_score=1.0,
                state=state if owner_id is not None else "unknown"))  # fmt: skip

        if false_rate > 0:  # boxes on things that are not bags: no owner, not in the truth
            if rng.random() < false_rate:
                cls = str(rng.choice(sorted(cfg["bags"])))
                floor = script.spot()
                w_b, h_b = cfg["bags"][cls]["size_m"]
                fb = box(floor[0], floor[1], w_b, 0.0, h_b)
                if fb is not None:
                    false_bags.append([next_id[0], cls, fb, t + script.u(tr["false_bag_s"])])
                    next_id[0] += 1
            false_bags[:] = [b for b in false_bags if b[3] >= t]
            for fid, cls, fb, _ in false_bags:
                frame_tracks.append(Track(track_id=fid, cls=cls, bbox=noisy(fb),
                                          score=round(rng.uniform(0.3, 0.7), 3)))  # fmt: skip
        tracks.append(TracksFrame(video_id=video_id, frame=k, t=t, tracks=frame_tracks))
        truth.append(OwnershipFrame(video_id=video_id, t=t, objects=objects))

    ids = {kind: {str(i): st[2] for (k, i), st in sorted(track_of.items()) if k == kind}
           for kind in ("person", "bag")}  # fmt: skip
    return tracks, truth, ids


def _dump(path: Path, records) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(r.model_dump_json() + "\n" for r in records)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n", type=int, required=True, help="number of scenes")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--config", type=Path, default=None, help="default configs/ownership/synthetic.yaml"
    )
    p.add_argument("--new-id-on-return-prob", type=float, default=None,
                help="override tracker.new_id_on_return_prob (0: corrected IDs)")  # fmt: skip
    a = p.parse_args(argv)
    cfg, indicators = load_config(a.config)
    if a.new_id_on_return_prob is not None:
        cfg["tracker"]["new_id_on_return_prob"] = a.new_id_on_return_prob

    a.out_dir.mkdir(parents=True, exist_ok=True)
    states, stories, frames = Counter(), Counter(), 0
    with open(a.out_dir / "scenes.jsonl", "w", encoding="utf-8") as meta_f:
        for i in range(a.n):
            s = generate_scene(a.seed, i, cfg, indicators)
            d = a.out_dir / s.video_id
            d.mkdir(exist_ok=True)
            _dump(d / "tracks.jsonl", s.tracks)
            _dump(d / "true_ownership.jsonl", s.ownership)
            meta_f.write(json.dumps({**s.meta, "config": cfg}) + "\n")
            frames += len(s.tracks)
            stories.update(x["story"] for x in s.meta["stories"])
            states.update(o.state for fr in s.ownership for o in fr.objects)
    minutes = frames / indicators["defaults"]["sample_fps"] / 60
    print(f"{a.n} scenes, {frames} frames ({minutes:.1f} min) -> {a.out_dir}")
    print(f"stories: {dict(stories)}\nbag-frame states: {dict(states)}")


if __name__ == "__main__":
    main()
