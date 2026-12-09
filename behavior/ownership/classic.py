"""Classic (non-deep) ownership baselines: logistic regression and gradient boosting per pair.

They answer "is deep learning needed at all?". Same pair features, data, splits and eval as the
learned models (behavior/ownership/learned.py), but no learned memory: each (person, object) pair
gets hand-made summary features of its history, computed online frame by frame. Like the learned
models' state, they update only while the person is in the frame with the object.

Features per pair (26): the latest pair features (7), their exponential moving averages over
`ema_short_s` (7) and `ema_long_s` (7), log seconds of contact and of co-motion so far, log seconds
since first seen with the object, in view now, log seconds since last seen.

Each pair is scored alone (binary cross-entropy, the "log loss" scikit-learn minimizes); the owner
is the most probable person if that reaches `inference.min_prob`. Rows are weighted so that every
episode counts the same in total, as in the learned models' loss.

    python -m behavior.ownership.classic --kind logreg \\
        --meva-train outputs/meva_pairs/train --meva-val outputs/meva_pairs/val

Writes <train.out_dir>/<name>/model.joblib and run.json. Settings: `classic:` in
configs/ownership/learned.yaml. Score with
`python -m evaluation.team2.ownership_eval --model learned --ckpt .../model.joblib`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np

from behavior.ownership import episodes as ep

CONTACT, COMOTION = 4, 6  # positions in PairFeatures.vector()
N_CLASSIC = 26
KINDS = ("logreg", "gbm")


class PairStats:
    """Scorer state and features for the classic models (the scorer interface of
    learned.compute_ownership: new / update / probs, with probs from a fitted classifier)."""

    def __init__(self, ccfg: dict, clf=None):
        self.tau_s, self.tau_l = ccfg["ema_short_s"], ccfg["ema_long_s"]
        self.clf = clf

    def new(self) -> dict:
        z = np.zeros((0, 7))
        return {"last_x": z, "ema_s": z, "ema_l": z, "cum": np.zeros((0, 2)),
                "first_t": np.zeros(0), "last_t": np.zeros(0), "prev_t": None}  # fmt: skip

    def update(self, st: dict, cols: list[int], x: np.ndarray, t: float) -> None:
        """Columns `cols` are in the frame with the object, with pair features x [len(cols), 7]."""
        x = np.asarray(x, dtype=np.float64)  # same arithmetic online as on the training rows
        dt = 0.1 if st["prev_t"] is None else min(max(t - st["prev_t"], 0.0), 1.0)
        st["prev_t"] = t
        grow = max(cols, default=-1) + 1 - len(st["first_t"])
        if grow > 0:
            for k in ("last_x", "ema_s", "ema_l"):
                st[k] = np.vstack([st[k], np.zeros((grow, 7))])
            st["cum"] = np.vstack([st["cum"], np.zeros((grow, 2))])
            st["first_t"] = np.append(st["first_t"], np.full(grow, np.nan))
            st["last_t"] = np.append(st["last_t"], np.full(grow, np.nan))
        if not cols:
            return
        c = np.asarray(cols)
        new = np.isnan(st["first_t"][c])
        for k, tau in (("ema_s", self.tau_s), ("ema_l", self.tau_l)):
            a = 1.0 - math.exp(-dt / tau)
            st[k][c] = np.where(new[:, None], x, st[k][c] + a * (x - st[k][c]))
        st["cum"][c] += x[:, [CONTACT, COMOTION]] * dt
        st["first_t"][c] = np.where(new, t, st["first_t"][c])
        st["last_t"][c] = t
        st["last_x"][c] = x

    def features(self, st: dict, cols: list[int], t: float) -> tuple[np.ndarray, np.ndarray]:
        """(features [P, 26] of every column, seen [P]: seen with the object by time t)."""
        seen = ~np.isnan(st["first_t"])
        vis = np.zeros(len(seen))
        vis[cols] = 1.0
        f = np.hstack([
            st["last_x"], st["ema_s"], st["ema_l"], np.log1p(st["cum"]),
            np.log1p(np.nan_to_num(t - st["first_t"]))[:, None], vis[:, None],
            np.log1p(np.nan_to_num(t - st["last_t"]))[:, None],
        ])  # fmt: skip
        return f, seen

    def probs(self, st: dict, cols: list[int], t: float) -> np.ndarray:
        f, seen = self.features(st, cols, t)
        p = np.zeros(len(seen))
        if seen.any():
            p[seen] = self.clf.predict_proba(f[seen])[:, 1]
        return p


def episode_rows(stats: PairStats, e: ep.Episode, every: int):
    """Replay one episode: (features, labels, frame index) of the seen columns at labeled frames
    (every `every`-th labeled frame)."""
    st, xs, ys, frame, n_lab = stats.new(), [], [], [], 0
    for k in range(len(e.t)):
        cols = np.flatnonzero(e.vis[k]).tolist()
        stats.update(st, cols, e.x[k, cols].astype(np.float64), float(e.t[k]))
        if not e.labeled[k]:
            continue
        n_lab += 1
        if (n_lab - 1) % every:
            continue
        f, seen = stats.features(st, cols, float(e.t[k]))
        xs.append(f[seen])
        ys.append(e.y[k, : len(seen)][seen])
        frame.append(np.full(int(seen.sum()), k))
    if not xs:
        return np.zeros((0, N_CLASSIC)), np.zeros(0), np.zeros(0, int)
    return np.vstack(xs), np.concatenate(ys), np.concatenate(frame)


def build_rows(stats: PairStats, data: list[tuple[ep.Episode, float]], every_syn: int):
    """All rows; each episode's rows add up to its weight."""
    xs, ys, ws, eid, fid = [], [], [], [], []
    for i, (e, w) in enumerate(data):
        every = every_syn if e.video_id.startswith("syn-") else 1
        x, y, frame = episode_rows(stats, e, every)
        if len(y) == 0:
            continue
        _, inv, per_frame = np.unique(frame, return_inverse=True, return_counts=True)
        xs.append(x)
        ys.append(y)
        # mean over the frame's people, then over frames: as in the learned models' loss
        ws.append(w / (len(per_frame) * per_frame[inv]))
        eid.append(np.full(len(y), i))
        fid.append(frame)
    return (np.vstack(xs), np.concatenate(ys), np.concatenate(ws), np.concatenate(eid),
            np.concatenate(fid))  # fmt: skip


def frame_accuracy(p, y, eid, fid, min_prob: float) -> tuple[int, int]:
    """Labeled frames where the picked owner (or "no owner") is a right answer."""
    right = n = 0
    order = np.lexsort((fid, eid))
    p, y, eid, fid = p[order], y[order], eid[order], fid[order]
    cut = np.flatnonzero(np.diff(eid) | np.diff(fid)) + 1
    for pp, yy in zip(np.split(p, cut), np.split(y, cut), strict=True):
        b = int(np.argmax(pp))
        right += bool(yy[b] > 0) if pp[b] >= min_prob else not (yy > 0).any()
        n += 1
    return right, n


def make_model(kind: str, ccfg: dict, seed: int):
    if kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), LogisticRegression(**ccfg["logreg"]))
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(**ccfg["gbm"], random_state=seed)


def fit(model, x, y, w):
    if hasattr(model, "steps"):  # pipeline: the weights go to the last step
        return model.fit(x, y, **{f"{model.steps[-1][0]}__sample_weight": w})
    return model.fit(x, y, sample_weight=w)


def load(path: Path) -> tuple[PairStats, dict]:
    ck = joblib.load(path)
    return PairStats(ck["config"]["classic"], ck["model"]), ck["config"]


def main(argv: list[str] | None = None) -> int:
    from behavior.ownership import train as tr

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", choices=KINDS, required=True)
    ap.add_argument("--meva-train", type=Path, help="meva_pairs output of the train split")
    ap.add_argument("--meva-val", type=Path, help="meva_pairs output of the val split")
    ap.add_argument("--name", help="run folder name (default: <kind>-s<seed>)")
    ap.add_argument("--seed", type=int, help="override train.seed")
    a = ap.parse_args(argv)
    cfg, rules_cfg, eval_cfg = tr.load_configs()
    tc, dc, ccfg = cfg["train"], cfg["data"], cfg["classic"]
    if a.seed is not None:
        tc["seed"] = a.seed
    np.random.seed(tc["seed"])
    syn_train = tr.synthetic_data(
        dc["synthetic_train_seed"], dc["synthetic_train_n"], cfg, rules_cfg
    )
    train = [(e, 1.0) for e in syn_train]
    if a.meva_train and tc["meva_weight"] > 0:
        train += [(e, tc["meva_weight"]) for e in tr.meva_data(a.meva_train, cfg, rules_cfg)]
    syn = eval_cfg["synthetic"]
    val = {"synthetic": tr.synthetic_data(syn["val_seed"], syn["val_n"], cfg, rules_cfg)}
    if a.meva_val:
        val["meva"] = tr.meva_data(a.meva_val, cfg, rules_cfg)

    stats = PairStats(ccfg)
    t0 = time.time()
    x, y, w, _, _ = build_rows(stats, train, ccfg["synthetic_every"])
    print(f"{a.kind}: {len(y)} training rows ({int(y.sum())} owner) in {time.time() - t0:.0f} s")
    model = fit(make_model(a.kind, ccfg, tc["seed"]), x, y, w)
    stats.clf = model
    name = a.name or f"{a.kind}-s{tc['seed']}"
    out_dir = Path(tr.ROOT) / tc["out_dir"] / name
    res = {"seconds": round(time.time() - t0, 1)}
    for k, v in val.items():
        vx, vy, _, veid, vfid = build_rows(stats, [(e, 1.0) for e in v], 1)
        r, n = frame_accuracy(model.predict_proba(vx)[:, 1], vy, veid, vfid,
                              cfg["inference"]["min_prob"])  # fmt: skip
        res[k] = {"accuracy": round(r / max(n, 1), 4), "n_frames": n}
    res["val_score"] = round(float(np.mean([res[k]["accuracy"] for k in val])), 4)
    run = {"kind": a.kind, "git_commit": tr.git_commit(), "config": cfg,
           "data": {"train_rows": int(len(y)), "train_episodes": len(train),
                    "meva_train": str(a.meva_train), "meva_val": str(a.meva_val),
                    "val_episodes": {k: len(v) for k, v in val.items()}},
           "result": res}  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"kind": a.kind, "model": model, "config": cfg}, out_dir / "model.joblib")
    (out_dir / "run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps(res))
    print(f"-> {out_dir / 'model.joblib'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
