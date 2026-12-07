"""Temporal thinning: a training-only augmentation against the posed-count shortcut.

MEVA boxes a person only during the activity, so the pattern of posed grid points in a window
(how many, where, with or without gaps) tracks the activity's duration and through it the class
(docs/results/p1.0 §5-6; window study, design doc D-W1-D-W4). Thinning removes posed points from
long training windows so that a short pattern no longer implies a short action.

    data.augment.thinning: {mode: crop | stride, p: 0.5, min_points: 8}

For each training window, with probability `p` (independent of the label), a target
m ~ Uniform{min_points, ..., frames} is drawn; a window with more than m posed points keeps m of
them, the others are emptied exactly as MEVA leaves unboxed frames (pose and boxes NaN):

  crop    m consecutive posed points at a random position: count AND span shrink together, local
          motion stays at native tempo with no gaps (random temporal cropping).
  stride  one random point in each of m equal segments of the posed points (the uniform sampling
          of Duan et al., CVPR 2022): the count shrinks, the span and the coarse global motion
          stay, but regular gaps appear inside the window.

Only training changes. Evaluation windows and the deployment path (`windows.build_window`,
`predict.py`) are untouched, so baselines and thinned models are scored on identical inputs.
Without `thinning` (or with mode `none`) no random number is drawn, so the baselines' training is
unchanged bit for bit for a given seed.

`pattern_screen` checks, before any training, that a thinning mode does not create a new
class-dependent artifact: a classifier that sees only the fill pattern (posed mask) must not do
better on thinned windows than on the original ones.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np

from behavior.actions.metrics import macro_f1
from behavior.actions.windows import PoseWindow

MODES = ("none", "crop", "stride")
LEVELS = ("count", "count_span", "pattern", "gaps")


def posed_mask(w: PoseWindow) -> np.ndarray:
    """(T,) bool: grid points with a full pose (all joints finite)."""
    return np.isfinite(w.kpts[:, :, 0]).all(axis=1)


def keep_only(w: PoseWindow, keep: np.ndarray) -> PoseWindow:
    """A copy of `w` with every posed point outside `keep` emptied (pose and boxes NaN)."""
    drop = np.setdiff1d(np.flatnonzero(posed_mask(w)), keep)
    if len(drop) == 0:
        return w
    kp, pb, ob = w.kpts.copy(), w.person_boxes.copy(), w.object_boxes.copy()
    kp[drop], pb[drop], ob[drop] = np.nan, np.nan, np.nan
    return replace(w, kpts=kp, person_boxes=pb, object_boxes=ob)


def thin(w: PoseWindow, mode: str, m: int, rng: np.random.Generator) -> PoseWindow:
    """Keep at most `m` posed points of `w` (see the module docstring for the modes)."""
    if mode not in MODES:
        raise ValueError(f"unknown thinning mode {mode!r}")
    posed = np.flatnonzero(posed_mask(w))
    if mode == "none" or len(posed) <= m:
        return w
    if mode == "crop":
        start = int(rng.integers(0, len(posed) - m + 1))
        keep = posed[start : start + m]
    else:  # stride: one random point per equal segment of the posed points
        edges = np.linspace(0, len(posed), m + 1)
        lo, hi = np.floor(edges[:-1]).astype(int), np.floor(edges[1:]).astype(int)
        keep = posed[[int(rng.integers(a, max(b, a + 1))) for a, b in zip(lo, hi, strict=True)]]
    return keep_only(w, keep)


def maybe_thin(w: PoseWindow, cfg: dict | None, rng: np.random.Generator) -> PoseWindow:
    """Training augmentation: `thin` with probability cfg['p'], m ~ U{min_points..frames}.
    Draws no random number when thinning is off (baselines stay bit-identical)."""
    if not cfg or cfg.get("mode", "none") == "none":
        return w
    if rng.random() >= cfg["p"]:
        return w
    t = len(w.kpts)
    lo = min(int(cfg["min_points"]), t)
    m = int(rng.integers(lo, t + 1))
    return thin(w, cfg["mode"], m, rng)


# ------------------------------------------------------------------ artifact screen (no model)


def pattern_features(mask: np.ndarray) -> dict[str, tuple]:
    """Descriptions of a posed mask: three levels of detail (each a superset of the last), count;
    count + span (first to last posed point); + start and number of gap-separated runs; and
    `gaps` alone (is there a gap inside the posed span)."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {"count": (0,), "count_span": (0, 0), "pattern": (0, 0, -1, 0), "gaps": (False,)}
    n, span = len(idx), int(idx[-1] - idx[0] + 1)
    runs = int(1 + (np.diff(idx) > 1).sum())
    return {
        "count": (n,),
        "count_span": (n, span),
        "pattern": (n, span, int(idx[0]), runs),
        "gaps": (runs > 1,),
    }


def rule_f1(train_keys, train_y, val_keys, val_y, num_classes: int) -> float:
    """Val macro-F1 of the plug-in rule 'most frequent train label for this key' (unseen keys:
    the overall most frequent train label). The same estimator as metrics.count_only_baseline,
    for any hashable key."""
    by: dict = {}
    for k, y in zip(train_keys, train_y, strict=True):
        by.setdefault(k, Counter())[int(y)] += 1
    overall = Counter(int(y) for y in train_y).most_common(1)[0][0]
    rule = {k: c.most_common(1)[0][0] for k, c in by.items()}
    pred = np.array([rule.get(k, overall) for k in val_keys])
    return macro_f1(np.asarray(val_y), pred, num_classes)


def _masks(windows, cfg, rng) -> list[np.ndarray]:
    return [posed_mask(maybe_thin(w, cfg, rng)) for w in windows]


def pattern_screen(
    train_windows,
    train_y,
    val_windows,
    val_y,
    classes: list[str],
    cfg: dict | None,
    seed: int = 0,
    tolerance: float = 0.01,
) -> dict:
    """How much the fill pattern alone says about the class, with and without thinning.

    Masks of the train windows (thinned with `cfg`, one random draw each) fit the plug-in rule;
    masks of the val windows (thinned the same way, independent draws) score it. Reported per
    feature level (count, count_span, pattern), plus per class the mean posed count and the share
    of windows with a gap inside the posed span. Pass/fail: `screen_verdict` (`tolerance` absorbs
    the randomness of one draw per window). Eval (centred) windows stand in for the random
    training windows on both sides."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, c in (("none", None), ("thinned", cfg)):
        tr, va = _masks(train_windows, c, rng), _masks(val_windows, c, rng)
        ftr = [pattern_features(m) for m in tr]
        fva = [pattern_features(m) for m in va]
        levels = {
            lv: rule_f1([f[lv] for f in ftr], train_y, [f[lv] for f in fva], val_y, len(classes))
            for lv in LEVELS
        }
        y = np.asarray(train_y)
        per_class = {}
        for i, cl in enumerate(classes):
            sel = [f for f, yy in zip(ftr, y, strict=True) if yy == i]
            per_class[cl] = {
                "mean_count": float(np.mean([f["count"][0] for f in sel])) if sel else None,
                "gap_share": float(np.mean([f["pattern"][3] > 1 for f in sel])) if sel else None,
            }
        out[name] = {"rule_macro_f1": levels, "per_class": per_class}
    out.update(
        screen_verdict(out["none"]["rule_macro_f1"], out["thinned"]["rule_macro_f1"], tolerance)
    )
    return out


def screen_verdict(none: dict, thinned: dict, tolerance: float = 0.01) -> dict:
    """Pass/fail of the artifact screen from rule macro-F1 per feature level.

    no_new_cue      count, count + span and the full pattern say no more with thinning;
    no_gap_cue      'has a gap' alone says no more with thinning, i.e. thinning did not make the
                    gaps it creates a class cue (they would appear only in long activities);
    reduction       how much less the full pattern says about the class (positive = less)."""
    gap_none, gap_thin = none["gaps"], thinned["gaps"]
    no_new = all(thinned[lv] <= none[lv] + tolerance for lv in ("count", "count_span", "pattern"))
    no_gap = gap_thin <= gap_none + tolerance
    return {
        "tolerance": tolerance,
        "no_new_cue": bool(no_new),
        "no_gap_cue": bool(no_gap),
        "gap_cue": {"none": gap_none, "thinned": gap_thin},
        "reduction": none["pattern"] - thinned["pattern"],
        "passes": bool(no_new and no_gap),
    }


# ------------------------------------------------------------------ class-wise distortion


def _q(v) -> dict:
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return {}
    p10, p50, p90 = np.percentile(v, [10, 50, 90])
    return {"mean": float(v.mean()), "p10": float(p10), "p50": float(p50), "p90": float(p90)}


def distortion_report(
    windows, labels, classes: list[str], cfg: dict | None, seed: int = 0, gap_tolerance=0.01
) -> dict:
    """What thinning does to each class's training inputs: posed count and posed span (first to
    last posed point) before and after (mean, p10, p50, p90), share of windows altered, mean
    share of posed points removed, and share of windows with a gap inside the span.

    `windows` are training windows as the model gets them before thinning
    (`PoseClips.train_window`). Thinning only shortens long inputs, so it alters long classes
    more by design; the checks are that it adds no gaps to any class (`no_new_gaps`, crop) and
    that the classes' median counts move closer (`median_count_range` shrinks)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(labels)
    per: dict = {c: {"before": [], "after": [], "altered": [], "removed": []} for c in classes}
    for w, yi in zip(windows, y, strict=True):
        a = posed_mask(w)
        t = maybe_thin(w, cfg, rng)
        b = posed_mask(t)
        d = per[classes[int(yi)]]
        d["before"].append(pattern_features(a))
        d["after"].append(pattern_features(b))
        d["altered"].append(t is not w)
        d["removed"].append(1 - b.sum() / max(a.sum(), 1))
    out = {"classes": {}}
    for c, d in per.items():
        if not d["before"]:
            continue
        side = {}
        for k in ("before", "after"):
            side[k] = {
                "count": _q([f["count_span"][0] for f in d[k]]),
                "span": _q([f["count_span"][1] for f in d[k]]),
                "gap_share": float(np.mean([f["gaps"][0] for f in d[k]])),
            }
        out["classes"][c] = {
            "n": len(d["before"]),
            **side,
            "altered_share": float(np.mean(d["altered"])),
            "removed_share_mean": float(np.mean(d["removed"])),
        }
    cl = out["classes"].values()
    out["no_new_gaps"] = bool(
        all(c["after"]["gap_share"] <= c["before"]["gap_share"] + gap_tolerance for c in cl)
    )
    med = {k: [c[k]["count"]["p50"] for c in cl] for k in ("before", "after")}
    out["median_count_range"] = {k: float(max(v) - min(v)) for k, v in med.items()}
    return out
