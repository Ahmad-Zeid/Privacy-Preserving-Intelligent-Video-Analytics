"""Real-data event evaluation and the detector-box shift, on tiny hand-written MEVA files and
synthetic tracks (CPU, no downloads)."""

import json

import numpy as np
import pytest
import yaml

from contracts.schemas import Track, TracksFrame
from evaluation.team2 import meva_events as me
from evaluation.team2 import track_shift as ts

CFG = me.load_cfg()
VAL_CLIP = "2018-03-05.13-10-00.13-15-00.hospital.G341"  # in val.csv
GOLDEN_CLIP = "2018-03-11.13-55-00.14-00-00.school.G330"  # golden C, held out
TYPES = {1: "person", 2: "person", 10: "bag"}


def write_clip(d, clip, acts, n_frames=300):
    """MEVA-layout KPF files: person 1 hands bag 10 to person 2 around frame 150 (5 s)."""
    d.mkdir(parents=True, exist_ok=True)
    types = [f"- {{'types': {{'cset3': {{'{t}': 1.0}}, 'id1': {i}}}}}\n" for i, t in TYPES.items()]
    (d / f"{clip}.types.yml").write_text("".join(types))
    geom = []
    for f in range(n_frames):
        bx = 300 if f < 150 else 360  # the bag moves from person 1 to person 2
        boxes = {1: (260, 100, 320, 340), 2: (340, 100, 400, 340), 10: (bx - 15, 280, bx + 15, 320)}
        for tid, (x1, y1, x2, y2) in boxes.items():
            geom.append(f"- {{'geom': {{'g0': '{x1} {y1} {x2} {y2}', 'id0': 0, 'id1': {tid}, "
                        f"'keyframe': True, 'ts0': {f}}}}}\n")  # fmt: skip
    (d / f"{clip}.geom.yml").write_text("".join(geom))
    lines = ["- {'meta': 'fake'}\n"]
    for i, (name, actors, (s, e)) in enumerate(acts):
        al = ", ".join(f"{{'id1': {a}, 'timespan': [{{'tsr0': [{s}, {e}]}}]}}" for a in actors)
        lines.append(f"- {{'act': {{'act2': {{'{name}': 1.0}}, 'actors': [{al}], 'id2': {i}, "
                     f"'timespan': [{{'tsr0': [{s}, {e}]}}]}}}}\n")  # fmt: skip
    (d / f"{clip}.activities.yml").write_text("".join(lines))


ACTS = [
    ("person_transfers_object", [1, 10, 2], (135, 165)),
    ("person_steals_object", [2, 10], (240, 270)),
    ("person_sits_down", [1], (0, 30)),  # no event indicator: not a true event
]


def test_true_events_are_meva_labels_in_video_seconds(tmp_path):
    write_clip(tmp_path, VAL_CLIP, ACTS)
    evs = me.true_events(VAL_CLIP, tmp_path / f"{VAL_CLIP}.activities.yml", CFG)
    assert [(e.type, e.t_start, e.t_end) for e in evs] == [
        ("handoff", 4.5, 5.5),
        ("taken_by_non_owner", 8.0, 9.0),
    ]
    assert all(e.evidence.rule == "meva_activity" for e in evs)


def test_only_validation_clips_are_accepted():
    me.check_validation_only([VAL_CLIP])
    with pytest.raises(SystemExit, match="decision 0010"):
        me.check_validation_only([GOLDEN_CLIP])


def test_wilson_interval():
    assert me.wilson(0, 0) is None
    lo, hi = me.wilson(3, 6)
    assert lo < 0.5 < hi and 0 <= lo and hi <= 1


def test_unlabeled_types_are_counted_not_scored(tmp_path):
    write_clip(tmp_path, VAL_CLIP, ACTS)
    true = me.true_events(VAL_CLIP, tmp_path / f"{VAL_CLIP}.activities.yml", CFG)
    hand = true[0].model_copy(update={"event_id": "p1", "t_start": 5.0})
    loit = true[0].model_copy(update={"event_id": "p2", "type": "loitering", "t_start": 1.0})
    ind = yaml.safe_load((me.CONFIGS / "indicators.yaml").read_text())
    res = me.score_run(true, [hand, loit], ind, set(CFG["true_events"].values()))
    assert res["per_type"]["handoff"]["tp"] == 1
    assert res["per_type"]["taken_by_non_owner"]["fn"] == 1
    assert res["per_type"]["abandoned_object"]["n_true"] == 0
    assert res["unscored_predictions"] == {"loitering": 1}
    (miss,) = res["failures"]["missed"]
    assert miss["type"] == "taken_by_non_owner" and miss["nearest_any_scored"]["type"] == "handoff"


def test_predictions_on_a_clip_without_labels_are_false_positives_not_an_error(tmp_path):
    import warnings

    write_clip(tmp_path, VAL_CLIP, ACTS)
    true = me.true_events(VAL_CLIP, tmp_path / f"{VAL_CLIP}.activities.yml", CFG)
    other = true[0].model_copy(update={"event_id": "p9", "video_id": "another_clip"})
    ind = yaml.safe_load((me.CONFIGS / "indicators.yaml").read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the real runs use -W error to catch silent fallbacks
        res = me.score_run(true, [other], ind, set(CFG["true_events"].values()))
    assert res["per_type"]["handoff"]["fp"] == 1


def frames(clip, n, shift=0, switch_at=None):
    """Synthetic tracks at 10 fps: two persons and a bag; optional box shift and an ID switch."""
    out = []
    for i in range(n):
        pid = 7 if switch_at is None or i < switch_at else 8
        out.append(TracksFrame(video_id=clip, frame=3 * i, t=round(i / 10, 3), tracks=[
            Track(track_id=pid, cls="person", bbox=(260 + shift, 100, 320 + shift, 340), score=0.9,
                  kpts=[[290.0, 120.0, 0.9]] * 17),
            Track(track_id=9, cls="handbag", bbox=(285, 280, 315, 320), score=0.8),
        ]))  # fmt: skip
    return out


def test_quality_and_box_matching():
    gt = [fr.model_copy(update={"tracks": [
        Track(track_id=1, cls="person", bbox=(260, 100, 320, 340), score=1.0),
        Track(track_id=2, cls="person", bbox=(600, 100, 660, 340), score=1.0),  # missed by Team 1
        Track(track_id=10, cls="bag", bbox=(285, 280, 315, 320), score=1.0),
    ]}) for fr in frames(VAL_CLIP, 20)]  # fmt: skip
    pred = frames(VAL_CLIP, 20, shift=5, switch_at=10)
    q = ts.quality(pred, CFG["video_fps"])
    assert q["records"] == 20 and q["t_increasing"] and q["max_frame_t_mismatch_s"] < 1e-6
    assert q["tracks_per_class"] == {"handbag": 1, "person": 2}
    assert q["person_boxes_with_kpts"] == 20
    b = ts.box_match(gt, pred, CFG)
    assert b["person_recall"] == 0.5 and b["person_precision"] == 1.0
    assert b["bag_recall"] == 1.0 and b["id_switches"] == 1
    assert b["matched_persons_with_kpts"] == 1.0


def test_window_shift_pairs_the_actor_track(tmp_path):
    torch = pytest.importorskip("torch")
    from behavior.actions.stgcn import build_model

    cfg = yaml.safe_load((me.CONFIGS / "actions/stgcn_pose.yaml").read_text())
    classes = ["pick_up", "put_down", "carry", "transfer", "enter", "exit", "sit_down", "stand_up"]
    torch.manual_seed(0)
    net = build_model(cfg, len(classes))
    ckpt = tmp_path / "best.pt"
    torch.save({"config": cfg, "classes": classes, "state_dict": net.state_dict()}, ckpt)
    gt = [fr.model_copy(update={"tracks": [
        Track(track_id=1, cls="person", bbox=(260, 100, 320, 340), score=1.0)]})
        for fr in frames(VAL_CLIP, 100)]  # fmt: skip
    for name, fr in (("gt", gt), ("pred", frames(VAL_CLIP, 100, shift=3))):
        d = tmp_path / name / VAL_CLIP
        d.mkdir(parents=True)
        (d / "tracks.jsonl").write_text("".join(f.model_dump_json() + "\n" for f in fr))
    (tmp_path / "w.csv").write_text(
        "window_id,clip_id,act_id,actor_id,start_frame,end_frame,label\n"
        f"w1,{VAL_CLIP},0,1,30,90,carry\nw2,{VAL_CLIP},1,5,30,90,pick_up\n"  # actor 5: no box
    )
    probs = np.full((2, 8), 0.01)
    probs[:, 2] = 0.93
    np.savez(tmp_path / "val_probs.npz", sample_ids=np.array(["w1", "w2"]),
             window_ends=np.array([8.0, 8.0]), probs=probs, labels=np.array([2, 0]),
             classes=np.array(classes))  # fmt: skip
    res = ts.window_shift([VAL_CLIP], tmp_path / "gt", tmp_path / "pred", ckpt,
                          tmp_path / "val_probs.npz", CFG, n_boot=10,
                          windows_csv=tmp_path / "w.csv")  # fmt: skip
    assert res["windows"] == 2 and res["paired"] == 1
    assert res["not_paired"] == {"actor_has_no_gt_box": 1}
    assert res["gt_box_macro_f1_paired"] == 1.0  # w1: carry predicted from the MEVA box
    json.dumps(res)  # serialisable


def test_run_scores_both_track_sources_with_rules_and_a_learned_model(tmp_path):
    pytest.importorskip("torch")
    from behavior.ownership import learned
    from behavior.ownership.pair_inputs import n_features

    lcfg = yaml.safe_load((me.CONFIGS / "ownership/learned.yaml").read_text())
    ckpt = tmp_path / "model.pt"
    learned.save_checkpoint(
        ckpt, learned.OwnershipNet("gru", lcfg["model"], n_features(lcfg)), lcfg, {}
    )
    pipe = tmp_path / "pipeline.yaml"
    pipe.write_text(yaml.safe_dump({"model": str(ckpt), "min_prob": 0.3, "switch_hold_s": 0.5}))
    ann = tmp_path / "ann" / "2018-03-05" / "13"  # MEVA's nested layout
    write_clip(ann, VAL_CLIP, ACTS)
    pred = tmp_path / "team1"
    res = None
    gt = me.gt_tracks(VAL_CLIP, ann, pred / VAL_CLIP / "tracks.jsonl")  # Team 1 = GT boxes here
    assert gt is not None
    res = me.run(tmp_path / "ann", pred, tmp_path / "out", None, CFG, [VAL_CLIP], pipe)
    assert set(res["results"]) == {"team1/rules", "team1/transformer", "gt/rules", "gt/transformer"}
    assert res["common_clips"] == [VAL_CLIP]
    assert res["true_events"] == {"handoff": 1, "taken_by_non_owner": 1}
    for r in res["results"].values():
        assert r["common_clips"]["per_type"]["handoff"]["n_true"] == 1
    assert (tmp_path / "out/runs/team1/transformer" / VAL_CLIP / "ownership.jsonl").exists()
    with pytest.raises(SystemExit, match="no fallback"):
        pipe.write_text(yaml.safe_dump({"model": str(tmp_path / "missing.pt"), "min_prob": 0.3,
                                        "switch_hold_s": 0.5}))  # fmt: skip
        me.run(tmp_path / "ann", pred, tmp_path / "out2", None, CFG, [VAL_CLIP], pipe)
