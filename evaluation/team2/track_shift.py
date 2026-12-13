"""Team 1's predicted tracks against MEVA ground truth on validation clips: quality checks and the
detector-box shift of the keypoint action model (docs/integration/team2-required-tracks.md §2,
audit 2026-12-08 §7b).

    python -m evaluation.team2.track_shift --pred-tracks TEAM1_DIR --gt-tracks GT_DIR \\
        --model outputs/study-v2-review/W32-s0/best.pt --val-probs .../W32-s0/val_probs.npz \\
        --out OUT

TEAM1_DIR / GT_DIR hold <clip>/tracks.jsonl (GT_DIR: written by evaluation.team2.meva_events from
MEVA's boxes). Clips: configs/meva_eval.yaml (validation only).

1. Quality of each Team 1 file (no ground truth needed): records, time step and gaps, frame / t
   consistency, tracks per class and their lengths, persons with keypoints.
2. Boxes per sampled frame against MEVA boxes, matched one to one by IoU (>= match_iou): person and
   bag recall / precision, person recall by box height, ID switches and tracks per ground-truth
   person, keypoints present on matched persons.
3. The shift: every val.csv window of these clips is scored by the frozen model twice, on poses
   from MEVA's box (its saved val probabilities) and on Team 1's track that follows the window's
   actor (IoU >= match_iou on at least window_match_share of the actor's frames in the window),
   at the same window end. Reported: windows with a matching track, macro-F1 on the paired
   windows for both sources, agreement, and macro-F1 over all windows with unmatched ones counted
   as wrong; bootstrap 95% intervals resample clips.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from contracts.schemas import TracksFrame
from contracts.validate import iter_records
from evaluation.team2.meva_events import CONFIGS, ROOT, check_validation_only, load_cfg
from evaluation.team2.score import git_commit

BAG_CLASSES = {"backpack", "handbag", "suitcase"}


def load(path: Path) -> list[TracksFrame]:
    return list(iter_records("tracks", path))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def greedy_match(gt: list, pred: list, thr: float) -> list[tuple[int, int, float]]:
    """One-to-one (gt index, pred index, IoU) pairs with IoU >= thr, highest IoU first."""
    cand = sorted(
        ((iou(g.bbox, p.bbox), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)),
        reverse=True,
    )
    used_g, used_p, out = set(), set(), []
    for v, i, j in cand:
        if v < thr:
            break
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            out.append((i, j, v))
    return out


def quality(frames: list[TracksFrame], video_fps: float) -> dict:
    """Checks that need no ground truth."""
    t = np.array([fr.t for fr in frames])
    dt = np.diff(t) if len(t) > 1 else np.array([])
    by_cls: dict[str, set] = defaultdict(set)
    life: dict[int, list[float]] = defaultdict(list)
    persons = with_kpts = dup = 0
    kconf = []
    for fr in frames:
        ids = [tr.track_id for tr in fr.tracks]
        dup += len(ids) - len(set(ids))
        for tr in fr.tracks:
            by_cls[tr.cls].add(tr.track_id)
            life[tr.track_id].append(fr.t)
            if tr.cls == "person":
                persons += 1
                if tr.kpts is not None:
                    with_kpts += 1
                    kconf.append(float(np.mean([k[2] for k in tr.kpts])))
    lengths = defaultdict(list)
    cls_of = {tid: c for c, ids in by_cls.items() for tid in ids}
    for tid, ts in life.items():
        lengths[cls_of[tid]].append(max(ts) - min(ts))
    return {
        "records": len(frames),
        "video_id": sorted({fr.video_id for fr in frames}),
        "t_first": float(t[0]) if len(t) else None,
        "t_last": float(t[-1]) if len(t) else None,
        "t_increasing": bool(np.all(dt > 0)) if len(dt) else True,
        "dt_median": float(np.median(dt)) if len(dt) else None,
        "gaps_over_0.15s": int(np.sum(dt > 0.15)),
        "max_gap_s": float(dt.max()) if len(dt) else None,
        "max_frame_t_mismatch_s": float(max(abs(fr.t - fr.frame / video_fps) for fr in frames)),
        "duplicate_ids_in_a_frame": dup,
        "tracks_per_class": {c: len(ids) for c, ids in sorted(by_cls.items())},
        "median_track_s_per_class": {
            c: round(float(np.median(v)), 1) for c, v in sorted(lengths.items())
        },  # fmt: skip
        "person_boxes": persons,
        "person_boxes_with_kpts": with_kpts,
        "mean_kpt_conf": round(float(np.mean(kconf)), 3) if kconf else None,
    }


def box_match(gt: list[TracksFrame], pred: list[TracksFrame], cfg: dict) -> dict:
    """Per-frame matching of persons and bags; frames paired by time (both sampled at 10 fps)."""
    thr, edges = cfg["match_iou"], cfg["height_edges_px"]
    gt_bags = set(cfg["gt_bag_types"])
    pred_at = {round(fr.t, 2): fr for fr in pred}
    c = Counter()
    by_h = defaultdict(lambda: [0, 0])  # bin -> [matched, total]
    ids_per_gt: dict[int, list[int]] = defaultdict(list)
    for fr in gt:
        pf = pred_at.get(round(fr.t, 2))
        if pf is None:
            c["gt_frames_without_prediction_frame"] += 1
            continue
        for kind, g_ok, p_ok in (
            ("person", lambda tr: tr.cls == "person", lambda tr: tr.cls == "person"),
            ("bag", lambda tr: tr.cls in gt_bags, lambda tr: tr.cls in BAG_CLASSES),
        ):
            g = [tr for tr in fr.tracks if g_ok(tr)]
            p = [tr for tr in pf.tracks if p_ok(tr)]
            m = greedy_match(g, p, thr)
            c[f"{kind}_tp"] += len(m)
            c[f"{kind}_gt"] += len(g)
            c[f"{kind}_pred"] += len(p)
            if kind != "person":
                continue
            matched = {i: j for i, j, _ in m}
            for i, tr in enumerate(g):
                h = tr.bbox[3] - tr.bbox[1]
                b = str(int(np.searchsorted(edges, h, side="right")))
                by_h[b][1] += 1
                if i in matched:
                    by_h[b][0] += 1
                    ids_per_gt[tr.track_id].append(p[matched[i]].track_id)
                    c["matched_person_with_kpts"] += p[matched[i]].kpts is not None
    switches = sum(sum(a != b for a, b in zip(v, v[1:], strict=False)) for v in ids_per_gt.values())
    labels = [f"<{edges[0]}"] + [f"{a}-{b}" for a, b in zip(edges, edges[1:], strict=False)]
    labels += [f">={edges[-1]}"]

    def ratio(a, b):
        return round(c[a] / c[b], 4) if c[b] else None

    return {
        "counts": dict(c),
        "person_recall": ratio("person_tp", "person_gt"),
        "person_precision": ratio("person_tp", "person_pred"),
        "bag_recall": ratio("bag_tp", "bag_gt"),
        "bag_precision": ratio("bag_tp", "bag_pred"),
        "person_recall_by_height_px": {
            labels[int(k)]: {"recall": round(v[0] / v[1], 4), "n": v[1]}
            for k, v in sorted(by_h.items())
            if v[1]
        },  # fmt: skip
        "id_switches": switches,
        "gt_persons_matched": len(ids_per_gt),
        "mean_pred_ids_per_gt_person": round(
            float(np.mean([len(set(v)) for v in ids_per_gt.values()])), 3
        )
        if ids_per_gt
        else None,
        "matched_persons_with_kpts": ratio("matched_person_with_kpts", "person_tp"),
    }


def actor_track(windows_gt: list[tuple[float, tuple]], pred_at: dict, thr: float) -> tuple:
    """(pred track id, share of the actor's frames it matches) best following the actor."""
    hits, n = Counter(), 0
    for t, box in windows_gt:
        pf = pred_at.get(round(t, 2))
        n += 1
        if pf is None:
            continue
        best = max(((iou(box, tr.bbox), tr.track_id) for tr in pf.tracks if tr.cls == "person"),
                   default=(0.0, None))  # fmt: skip
        if best[0] >= thr:
            hits[best[1]] += 1
    if not hits or n == 0:
        return None, 0.0
    tid, k = hits.most_common(1)[0]
    return tid, k / n


def window_shift(
    clips, gt_dir, pred_dir, model_path, val_probs, cfg, seed=0, n_boot=2000,
    windows_csv: Path = ROOT / "data" / "splits" / "val.csv",
) -> dict:  # fmt: skip
    """Same windows, same model, same window end: poses from MEVA's box vs from Team 1's track."""
    from behavior.actions.metrics import macro_f1
    from behavior.actions.predict import ActionModel, person_sequences
    from behavior.actions.windows import build_window, window_seconds

    model = ActionModel.load(model_path)
    dc = model.cfg["data"]
    win_s = window_seconds(dc)
    d = np.load(val_probs, allow_pickle=True)
    classes = [str(c) for c in d["classes"]]
    if classes != list(model.classes):
        raise ValueError(f"class order differs: {classes} vs {model.classes}")
    row_of = {str(s): i for i, s in enumerate(d["sample_ids"])}
    with open(windows_csv) as f:
        rows = [r for r in csv.DictReader(f) if r["clip_id"] in set(clips)]
    per_clip = defaultdict(list)  # clip -> [(label, gt_pred, det_pred or -1)]
    unmatched = Counter()
    for clip in clips:
        gt = load(gt_dir / clip / "tracks.jsonl")
        pred = load(pred_dir / clip / "tracks.jsonl")
        pred_at = {round(fr.t, 2): fr for fr in pred}
        seqs = person_sequences(pred)
        actor_boxes: dict[int, list] = defaultdict(list)
        for fr in gt:
            for tr in fr.tracks:
                if tr.cls == "person":
                    actor_boxes[tr.track_id].append((fr.t, tr.bbox))
        for r in (r for r in rows if r["clip_id"] == clip):
            i = row_of.get(r["window_id"])
            if i is None:
                unmatched["window_not_in_val_probs"] += 1
                continue
            t_end, y = float(d["window_ends"][i]), int(d["labels"][i])
            gt_pred = int(np.argmax(d["probs"][i]))
            boxes = [(t, b) for t, b in actor_boxes.get(int(r["actor_id"]), [])
                     if t_end - win_s <= t <= t_end + 1e-6]  # fmt: skip
            tid, share = actor_track(boxes, pred_at, cfg["match_iou"]) if boxes else (None, 0.0)
            det = -1
            if tid is not None and share >= cfg["window_match_share"]:
                s = seqs[tid]
                w = build_window(s["times"], s["kpts"], s["boxes"], s["objs"], t_end, dc)
                if w.pose_frames() >= model.cfg["inference"]["min_pose_frames"]:
                    probs = model(w)
                    det = classes.index(max(probs, key=probs.get))
                else:
                    unmatched["track_found_too_few_pose_frames"] += 1
            else:
                unmatched["no_track_follows_actor" if boxes else "actor_has_no_gt_box"] += 1
            per_clip[clip].append((y, gt_pred, det))
    k = len(classes)

    def summary(items):
        a = np.array(items, dtype=int).reshape(-1, 3)
        paired = a[a[:, 2] >= 0]
        n, m = len(a), len(paired)
        return {
            "windows": n,
            "paired": m,
            "gt_box_macro_f1_all": macro_f1(a[:, 0], a[:, 1], k) if n else None,
            "gt_box_macro_f1_paired": macro_f1(paired[:, 0], paired[:, 1], k) if m else None,
            "team1_macro_f1_paired": macro_f1(paired[:, 0], paired[:, 2], k) if m else None,
            # unmatched windows (-1) count as wrong
            "team1_macro_f1_all": _f1_with_abstain(a[:, 0], a[:, 2], k) if n else None,
            "agreement_paired": float(np.mean(paired[:, 1] == paired[:, 2])) if m else None,
        }

    all_items = [x for v in per_clip.values() for x in v]
    res = summary(all_items)
    res["not_paired"] = dict(unmatched)
    res["per_clip"] = {c: summary(v) for c, v in per_clip.items()}
    # bootstrap over clips: drop in macro-F1 on paired windows (gt box - team1)
    rng = np.random.default_rng(seed)
    names = [c for c in per_clip if per_clip[c]]
    deltas = []
    for _ in range(n_boot):
        pick = rng.choice(names, size=len(names), replace=True)
        s = summary([x for c in pick for x in per_clip[c]])
        if s["paired"]:
            deltas.append(s["gt_box_macro_f1_paired"] - s["team1_macro_f1_paired"])
    if deltas:
        res["paired_drop_macro_f1"] = round(res["gt_box_macro_f1_paired"]
                                            - res["team1_macro_f1_paired"], 4)  # fmt: skip
        res["paired_drop_ci95"] = [round(float(np.percentile(deltas, q)), 4) for q in (2.5, 97.5)]
    res["classes"] = classes
    return res


def _f1_with_abstain(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Macro-F1 over the label set of y and p, where p = -1 (no prediction) is always wrong."""
    labels = sorted(set(y.tolist()) | (set(p.tolist()) - {-1}))
    f1s = []
    for c in labels:
        tp = int(np.sum((p == c) & (y == c)))
        fp = int(np.sum((p == c) & (y != c)))
        fn = int(np.sum((p != c) & (y == c)))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def run(pred_dir: Path, gt_dir: Path, model: Path | None, val_probs: Path | None, out: Path,
        cfg: dict, clips: list[str] | None = None) -> dict:  # fmt: skip
    clips = clips or cfg["clips"]
    check_validation_only(clips)
    res = {"commit": git_commit(), "split": "val", "config": "configs/meva_eval.yaml",
           "clips": clips, "quality": {}, "boxes": {}}  # fmt: skip
    for clip in clips:
        pred = load(pred_dir / clip / "tracks.jsonl")
        res["quality"][clip] = quality(pred, cfg["video_fps"])
        g = gt_dir / clip / "tracks.jsonl"
        if g.exists():
            res["boxes"][clip] = box_match(load(g), pred, cfg)
    with_gt = [c for c in clips if (gt_dir / c / "tracks.jsonl").exists()]
    if model is not None and val_probs is not None and with_gt:
        res["window_shift"] = window_shift(with_gt, gt_dir, pred_dir, model, val_probs, cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "track_shift.json").write_text(json.dumps(res, indent=1))
    return res


def figures(res: dict, out_dir: Path) -> list[Path]:
    """Two PNGs: person recall by box height; W32 macro-F1 on MEVA boxes vs Team 1 tracks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from behavior.actions.study_report import BLUE, GRID, INK, MUTED, ORANGE, _style

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    bins = ["<50", "50-100", "100-200", ">=200"]
    hit, n = Counter(), Counter()
    for b in res["boxes"].values():
        for h, v in b["person_recall_by_height_px"].items():
            hit[h] += v["recall"] * v["n"]
            n[h] += v["n"]
    have = [h for h in bins if n[h]]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.bar(range(len(have)), [hit[h] / n[h] for h in have], 0.6, color=BLUE)
    for i, h in enumerate(have):
        ax.text(i, hit[h] / n[h] + 0.02, f"{hit[h] / n[h]:.2f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(have)), [f"{h} px\n(n={n[h]:,})" for h in have], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("person recall vs MEVA boxes", color=INK, fontsize=9)
    ax.set_title("Team 1 tracks, 9 val clips, IoU >= 0.5", fontsize=9, color=MUTED, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6)
    _style(ax)
    fig.savefig(out_dir / "team1_person_recall_by_height.png", dpi=200, bbox_inches="tight",
                facecolor="white")  # fmt: skip
    plt.close(fig)
    paths.append(out_dir / "team1_person_recall_by_height.png")

    w = res.get("window_shift")
    if w:
        fig, ax = plt.subplots(figsize=(5.6, 3.0))
        rows = (("MEVA boxes, paired", w["gt_box_macro_f1_paired"], BLUE),
                ("Team 1 tracks, paired", w["team1_macro_f1_paired"], ORANGE),
                ("MEVA boxes, all", w["gt_box_macro_f1_all"], BLUE),
                ("Team 1 tracks, all", w["team1_macro_f1_all"], ORANGE))  # fmt: skip
        for i, (lab, v, col) in enumerate(rows):
            ax.barh(i, v, 0.6, color=col, alpha=1.0 if "paired" in lab else 0.55)
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", color=INK, fontsize=9)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("W32-s0 macro-F1 on the same val windows", color=INK, fontsize=9)
        title = (f"paired = {w['paired']} of {w['windows']} windows a Team 1 track follows; "
                 "all = unfollowed counted wrong")  # fmt: skip
        ax.set_title(title, fontsize=8, color=MUTED, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        _style(ax)
        fig.savefig(out_dir / "detector_box_shift.png", dpi=200, bbox_inches="tight",
                    facecolor="white")  # fmt: skip
        plt.close(fig)
        paths.append(out_dir / "detector_box_shift.png")
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--pred-tracks", type=Path, required=True)
    p.add_argument("--gt-tracks", type=Path, required=True)
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--val-probs", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--figures", action="store_true")
    a = p.parse_args(argv)
    res = run(
        a.pred_tracks,
        a.gt_tracks,
        a.model,
        a.val_probs,
        a.out,
        load_cfg(CONFIGS / "meva_eval.yaml"),
    )
    print(json.dumps({k: res[k] for k in ("boxes", "window_shift") if k in res}, indent=1)[:4000])
    if a.figures:
        figures(res, a.out / "figures")
    print(f"-> {a.out / 'track_shift.json'}")


if __name__ == "__main__":
    main()
