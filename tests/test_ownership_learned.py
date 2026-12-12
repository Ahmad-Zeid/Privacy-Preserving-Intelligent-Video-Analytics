"""Episodes, the GRU and pair-transformer ownership models, and their training loss (CPU)."""

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from behavior.ownership import episodes as ep
from behavior.ownership.pair_inputs import n_features
from behavior.ownership.synthetic import generate_scene, load_config
from contracts.schemas import Track, TracksFrame

ROOT = Path(__file__).resolve().parents[1]
RULES = yaml.safe_load((ROOT / "configs" / "ownership" / "rules.yaml").read_text())
CFG = yaml.safe_load((ROOT / "configs" / "ownership" / "learned.yaml").read_text())
SYN, IND = load_config()
NF = n_features(CFG)


def scene():
    return generate_scene(0, 3, SYN, IND, stories=["handoff"], n_bystanders=1)


def test_synthetic_episodes_label_the_true_owner_on_seen_columns():
    s = scene()
    eps = ep.synthetic_episodes(s.tracks, s.ownership, RULES, CFG)
    truth = {(o.object_track_id, tf.t): o.owner_track_id for tf in s.ownership for o in tf.objects}
    assert eps
    for e in eps:
        assert e.x.shape == (len(e.t), len(e.person_ids), NF)
        assert (e.y.sum(1)[e.labeled] <= 1).all()
        assert not (e.y > 0)[~e.seen].any()  # never a label on someone not seen yet
        for k in np.flatnonzero(e.labeled):
            owner = truth[(e.object_id, round(float(e.t[k]), 3))]
            assert e.person_ids[int(e.y[k].argmax())] == owner
    owners = {e.person_ids[int(e.y[k].argmax())] for e in eps for k in np.flatnonzero(e.labeled)}
    assert len(owners) == 2  # the handoff moves ownership


def frame(i, people, objects):
    tracks = [Track(track_id=p, cls="person", bbox=(x - 30, 160, x + 30, 330), score=0.9)
              for p, x in people]  # fmt: skip
    tracks += [Track(track_id=o, cls="bag", bbox=(x - 15, 300, x + 15, 330), score=0.9)
               for o, x in objects]  # fmt: skip
    return TracksFrame(video_id="v", frame=i, t=i / 10, tracks=tracks)


def test_meva_episode_is_labeled_once_at_its_end_with_the_activity_people():
    frames = [
        frame(i, [(1, 400), (2, 600 + i)], [(3, 410)] if 2 <= i <= 8 else []) for i in range(12)
    ]
    pairs = [{"act_id": 7, "object_id": 3, "person_id": 1, "t_start": 0.3, "t_end": 0.7}]
    cfg = copy.deepcopy(CFG)
    cfg["data"] |= {"meva_context_s": 0.0, "meva_label": "last"}
    (e,) = ep.meva_episodes(frames, pairs, RULES, cfg)
    assert e.person_ids == [1, 2] and len(e.t) == 5  # frames 3..7: inside [t_start, t_end]
    assert e.labeled.tolist() == [False] * 4 + [True]
    assert e.y[-1].tolist() == [1.0, 0.0]


def test_episodes_survive_save_and_load(tmp_path):
    s = scene()
    eps = ep.synthetic_episodes(s.tracks, s.ownership, RULES, CFG)
    ep.save(eps, tmp_path / "e.npz", {"a": 1})
    back, meta = ep.load(tmp_path / "e.npz")
    assert meta == {"a": 1} and len(back) == len(eps)
    for a, b in zip(eps, back, strict=True):
        assert a.person_ids == b.person_ids and a.object_id == b.object_id
        for k in ("t", "x", "vis", "gap", "seen", "y", "labeled"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))


@pytest.mark.parametrize("kind", ["mlp", "gru", "lstm", "transformer"])
def test_online_inference_matches_the_training_forward_pass(kind):
    torch = pytest.importorskip("torch")
    from behavior.ownership import learned, train

    torch.manual_seed(0)
    model = learned.OwnershipNet(kind, CFG["model"], NF).eval()
    cfg = copy.deepcopy(CFG)
    cfg["inference"]["min_prob"] = 0.0  # always pick someone, to compare the argmax
    s = scene()
    eps = ep.synthetic_episodes(s.tracks, s.ownership, RULES, CFG)
    pred = learned.compute_ownership(s.tracks, model, cfg, RULES, IND["indicators"])
    online = {(o.object_track_id, f.t): o for f in pred for o in f.objects}
    for e in eps:
        e.labeled[:] = True  # score every frame
        with torch.no_grad():
            logits, _, sel = train.forward(model, train.collate([e], [1.0]))
            p = model.probs(logits, sel["seen"]).numpy()
        for k in range(len(e.t)):
            if not e.seen[k].any():
                continue
            o = online[(e.object_id, round(float(e.t[k]), 3))]
            assert o.owner_track_id == e.person_ids[int(p[k].argmax())]
            assert o.owner_score == pytest.approx(p[k].max(), abs=1e-3)


@pytest.mark.parametrize("kind", ["mlp", "gru", "lstm", "transformer"])
def test_a_few_training_steps_lower_the_loss(kind):
    torch = pytest.importorskip("torch")
    from behavior.ownership import learned, train

    torch.manual_seed(0)
    model = learned.OwnershipNet(kind, CFG["model"], NF)
    s = scene()
    eps = ep.synthetic_episodes(s.tracks, s.ownership, RULES, CFG)
    d = train.collate(eps, [1.0] * len(eps))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(15):
        logits, episode, sel = train.forward(model, d)
        loss = train.loss_fn(model, logits, episode, sel, d["w"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all() and losses[-1] < losses[0]


def test_batches_never_mix_sources_and_respect_the_cell_cap():
    pytest.importorskip("torch")
    from behavior.ownership import train

    def fake(video_id, n_t, n_p):
        z = np.zeros((n_t, n_p), bool)
        return ep.Episode(video_id, 1, list(range(n_p)), np.arange(n_t, dtype=float),
                          np.zeros((n_t, n_p, 7), np.float32), z, z.astype(np.float32), z,
                          z.astype(np.float32), np.zeros(n_t, bool))  # fmt: skip

    data = [(fake("syn-0-00001", 100, 4), 1.0) for _ in range(5)]
    data += [(fake("meva-clip", 50, 30), 1.0) for _ in range(3)] + [
        (fake("meva-clip", 900, 200), 1.0)
    ]
    sizes = []
    for d in train.batches(data, size=4, max_cells=5000, rng=None):
        b, n_t, n_p = d["vis"].shape
        sizes.append((b, n_t, n_p))
        assert b == 1 or b * n_t * n_p <= 5000
    assert sizes == [(3, 50, 30), (1, 900, 200), (4, 100, 4), (1, 100, 4)]


@pytest.mark.parametrize("kind", ["logreg", "gbm"])
def test_classic_models_score_the_same_online_as_on_their_training_rows(kind):
    pytest.importorskip("sklearn")
    from behavior.ownership import classic, learned

    s = scene()
    eps = ep.synthetic_episodes(s.tracks, s.ownership, RULES, CFG)
    stats = classic.PairStats(CFG["classic"], n_f=NF)
    x, y, w, eid, fid = classic.build_rows(stats, [(e, 1.0) for e in eps], 1)
    for e in range(len(eps)):  # each episode's weights add up to its weight (1)
        assert w[eid == e].sum() == pytest.approx(1.0)
    stats.clf = classic.fit(classic.make_model(kind, CFG["classic"], 0), x, y, w)
    p = stats.clf.predict_proba(x)[:, 1]
    cfg = copy.deepcopy(CFG)
    cfg["inference"]["min_prob"] = 0.0
    pred = learned.compute_ownership(s.tracks, stats, cfg, RULES, IND["indicators"])
    online = {(o.object_track_id, f.t): o for f in pred for o in f.objects}
    for i, e in enumerate(eps):
        for k in np.unique(fid[eid == i]):
            rows = (eid == i) & (fid == k)
            o = online[(e.object_id, round(float(e.t[k]), 3))]
            assert o.owner_score == pytest.approx(p[rows].max(), abs=1e-3)


@pytest.mark.parametrize("kind", ["gru", "transformer", "logreg"])
def test_an_object_alone_in_the_frame_gets_no_owner_and_no_crash(kind):
    torch = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from behavior.ownership import classic, learned

    frames = [frame(i, [(1, 400)] if i < 3 else [], [(3, 410)]) for i in range(6)]
    if kind == "logreg":
        scorer = classic.PairStats(CFG["classic"], n_f=NF)
        x = np.vstack([np.zeros(scorer.n_out), np.ones(scorer.n_out)])
        scorer.clf = classic.fit(classic.make_model("logreg", CFG["classic"], 0), x,
                                 np.array([0, 1]), np.ones(2))  # fmt: skip
    else:
        torch.manual_seed(0)
        scorer = learned.OwnershipNet(kind, CFG["model"], NF).eval()
    pred = learned.compute_ownership(frames, scorer, CFG, RULES, IND["indicators"])
    assert len(pred) == 6 and all(len(f.objects) == 1 for f in pred)


def test_epoch_is_selected_on_validation_loss_by_default():
    pytest.importorskip("torch")
    from behavior.ownership.train import epoch_score

    epochs = [{"val_loss": 0.50, "val_accuracy": 0.90}, {"val_loss": 0.40, "val_accuracy": 0.88}]
    assert min(range(2), key=lambda i: epoch_score(epochs[i], "loss")) == 1
    assert min(range(2), key=lambda i: epoch_score(epochs[i], "accuracy")) == 0
    with pytest.raises(SystemExit):
        epoch_score(epochs[0], "f1")


def test_meva_second_half_labels_every_frame_from_the_middle_of_the_activity():
    frames = [
        frame(i, [(1, 400), (2, 600 + i)], [(3, 410)] if 2 <= i <= 8 else []) for i in range(12)
    ]
    pairs = [{"act_id": 7, "object_id": 3, "person_id": 1, "t_start": 0.3, "t_end": 0.7}]
    cfg = copy.deepcopy(CFG)
    cfg["data"] |= {"meva_context_s": 0.0, "meva_label": "second_half"}
    (e,) = ep.meva_episodes(frames, pairs, RULES, cfg)
    assert e.labeled.tolist() == [False, False, True, True, True]  # t >= 0.5
    assert (e.y[e.labeled] == [1.0, 0.0]).all()


def test_extra_inputs_behind_approach_and_who_brought_it():
    from behavior.ownership.pair_inputs import EXTRA, PairInputs

    assert NF == 7 + len(EXTRA)

    def fr(i, people):
        tracks = [Track(track_id=p, cls="person", bbox=(x - 30, foot - 170, x + 30, foot),
                        score=0.9) for p, x, foot in people]  # fmt: skip
        tracks.append(Track(track_id=9, cls="bag", bbox=(395, 300, 425, 330), score=0.9))
        return TracksFrame(video_id="v", frame=i, t=i / 10, tracks=tracks)

    inputs = PairInputs(RULES, CFG)
    # person 1 stands at the bag from the start; person 2 (behind it: feet 60 px higher) walks in
    for i in range(30):
        people = [(1, 400, 330)] + ([(2, 700 - 10 * (i - 25), 270)] if i >= 25 else [])
        _, _, _, x = inputs(fr(i, people))
    one, two = x[(9, 1)], x[(9, 2)]
    col = dict(zip(EXTRA, range(7, NF), strict=True))
    assert one[col["foot_dy_m"]] == pytest.approx(0.0)
    assert two[col["foot_dy_m"]] > CFG["extra_features"]["depth_tol_m"]
    assert two[col["approach_mps"]] > 0  # walking toward the bag
    assert one[col["approach_mps"]] == 0.0  # standing still
    assert one[col["brought_present"]] == 1.0 and two[col["brought_present"]] == 0.0
    assert one[col["brought_dist_m"]] < two[col["brought_dist_m"]]


def test_without_extra_features_the_inputs_are_the_seven_shared_ones():
    cfg = copy.deepcopy(CFG)
    cfg["extra_features"]["enabled"] = False
    s = scene()
    e = ep.synthetic_episodes(s.tracks, s.ownership, RULES, cfg)[0]
    assert e.x.shape[-1] == 7 == n_features({})  # old configs: no extra_features key


def test_meva_share_sets_the_source_balance_and_weights_count_across_batches():
    torch = pytest.importorskip("torch")
    from behavior.ownership import learned, train

    tc = {"meva_share": 0.5, "meva_weight": 1.0}
    assert train.source_weights(100, 400, tc) == pytest.approx(0.25)  # 400 x 0.25 = 100
    assert train.source_weights(100, 400, {**tc, "meva_share": None}) == 1.0
    with pytest.raises(SystemExit):
        train.source_weights(1, 1, {**tc, "meva_share": 1.0})
    torch.manual_seed(0)
    model = learned.OwnershipNet("gru", CFG["model"], NF)
    s = scene()
    eps = ep.synthetic_episodes(s.tracks, s.ownership, RULES, CFG)
    d = train.collate(eps, [1.0] * len(eps))
    logits, episode, sel = train.forward(model, d)
    full = train.loss_fn(model, logits, episode, sel, d["w"], norm=4)
    half = train.loss_fn(model, logits, episode, sel, d["w"] / 2, norm=4)
    assert half.item() == pytest.approx(full.item() / 2)  # a weighted mean would not change


def test_transformer_batches_cap_the_attention_cost_of_labeled_frames():
    pytest.importorskip("torch")
    from behavior.ownership import train

    def fake(n_t, n_p, n_lab):
        z = np.zeros((n_t, n_p), bool)
        lab = np.zeros(n_t, bool)
        lab[:n_lab] = True
        return ep.Episode("meva-clip", 1, list(range(n_p)), np.arange(n_t, dtype=float),
                          np.zeros((n_t, n_p, NF), np.float32), z, z.astype(np.float32), z,
                          z.astype(np.float32), lab)  # fmt: skip

    data = [(fake(20, 9, 10), 1.0) for _ in range(6)]  # 10 labeled frames x 100 each
    plain = [d["vis"].shape[0] for d in train.batches(data, 16, 10**6, None)]
    capped = [d["vis"].shape[0] for d in train.batches(data, 16, 10**6, None, max_attn=2000)]
    assert plain == [6] and capped == [2, 2, 2]


def test_episode_cache_is_reused_when_the_settings_match(tmp_path):
    pytest.importorskip("torch")
    from behavior.ownership import train

    built = []

    def build():
        built.append(1)
        return ep.synthetic_episodes(scene().tracks, scene().ownership, RULES, CFG)

    meta = {"inputs": ("a", "b"), "n": 1}  # a tuple comes back from the file as a list
    train._cached(tmp_path / "x.npz", meta, build)
    train._cached(tmp_path / "x.npz", meta, build)
    assert len(built) == 1


def test_chunked_transformer_scores_match_and_give_the_same_gradients():
    torch = pytest.importorskip("torch")
    from behavior.ownership import learned, train

    torch.manual_seed(0)
    model = learned.OwnershipNet("transformer", CFG["model"], NF).eval()  # no dropout
    s = scene()
    eps = ep.synthetic_episodes(s.tracks, s.ownership, RULES, CFG)
    d = train.collate(eps, [1.0] * len(eps))
    grads = []
    for max_attn in (None, 50):  # 50 -> a few labeled frames per chunk
        model.zero_grad()
        logits, episode, sel = train.forward(model, d, max_attn)
        train.loss_fn(model, logits, episode, sel, d["w"]).backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
        if max_attn is None:
            full = logits.detach()
        else:
            torch.testing.assert_close(logits.detach(), full, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_a_batch_without_labeled_frames_scores_nothing(kind):
    pytest.importorskip("torch")
    from behavior.ownership import learned, train

    model = learned.OwnershipNet(kind, CFG["model"], NF)
    s = scene()
    e = ep.synthetic_episodes(s.tracks, s.ownership, RULES, CFG)[0]
    e.labeled[:] = False
    logits, episode, _ = train.forward(model, train.collate([e], [1.0]), max_attn=10**6)
    assert len(logits) == 0 and len(episode) == 0


def test_set_overrides_existing_settings_only():
    pytest.importorskip("torch")
    from behavior.ownership.train import apply_override

    cfg = copy.deepcopy(CFG)
    apply_override(cfg, "train.meva_share=0.3")
    apply_override(cfg, "extra_features.enabled=false")
    apply_override(cfg, "model.d_model=64")
    assert cfg["train"]["meva_share"] == 0.3 and cfg["extra_features"]["enabled"] is False
    assert cfg["model"]["d_model"] == 64
    for bad in ("train.meva_shar=0.3", "trian.lr=1", "train.lr"):
        with pytest.raises(SystemExit):
            apply_override(cfg, bad)


FIXTURE = ROOT / "contracts" / "fixtures" / "tracks.sample.jsonl"


def _owners(path):
    from contracts.validate import iter_records

    return [(f.t, o.object_track_id, o.owner_track_id, o.owner_score, o.state)
            for f in iter_records("ownership", path) for o in f.objects]  # fmt: skip


@pytest.mark.parametrize("kind", ["gru", "transformer", "logreg"])
def test_pipeline_runs_a_trained_ownership_model(tmp_path, kind):
    torch = pytest.importorskip("torch")
    from behavior.ownership import learned
    from behavior.run import run as run_behavior
    from contracts.validate import iter_records, validate_file

    if kind == "logreg":
        pytest.importorskip("sklearn")
        import joblib

        from behavior.ownership import classic

        stats = classic.PairStats(CFG["classic"], n_f=NF)
        x = np.vstack([np.zeros(stats.n_out), np.ones(stats.n_out)])
        model = classic.fit(classic.make_model("logreg", CFG["classic"], 0), x,
                            np.array([0, 1]), np.ones(2))  # fmt: skip
        path = tmp_path / "m.joblib"
        joblib.dump({"kind": "logreg", "model": model, "config": CFG}, path)
    else:
        torch.manual_seed(0)
        path = tmp_path / "m.pt"
        learned.save_checkpoint(path, learned.OwnershipNet(kind, CFG["model"], NF), CFG, {})

    frames = list(iter_records("tracks", FIXTURE))
    scorer, cfg = learned.load_scorer(path)
    cfg["inference"]["min_prob"] = 0.0
    direct = learned.compute_ownership(frames, scorer, cfg, RULES, IND["indicators"])

    run_behavior(FIXTURE, tmp_path / "a", ownership_model=path, ownership_threshold=0.0)
    validate_file("ownership", tmp_path / "a" / "ownership.jsonl")
    validate_file("events", tmp_path / "a" / "events.jsonl")
    got = _owners(tmp_path / "a" / "ownership.jsonl")
    assert got == [(f.t, o.object_track_id, o.owner_track_id, o.owner_score, o.state)
                   for f in direct for o in f.objects]  # fmt: skip
    assert any(owner is not None for _, _, owner, _, _ in got)

    # a threshold no probability reaches: nobody owns anything
    run_behavior(FIXTURE, tmp_path / "b", ownership_model=path, ownership_threshold=1.01)
    assert all(owner is None for _, _, owner, _, _ in _owners(tmp_path / "b" / "ownership.jsonl"))


def test_pipeline_rules_with_a_threshold_or_hold_is_refused(tmp_path):
    from behavior.run import main, run

    with pytest.raises(ValueError):
        run(FIXTURE, tmp_path, ownership_model="rules", ownership_threshold=0.5)
    with pytest.raises(ValueError):
        run(FIXTURE, tmp_path, ownership_model="rules", ownership_switch_hold_s=1.0)
    with pytest.raises(SystemExit):
        main([str(FIXTURE), "--out-dir", str(tmp_path), "--ownership-model", "rules",
              "--ownership-threshold", "0.5"])  # fmt: skip


def _pipeline_yaml(tmp_path, model, **kw):
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump({"model": str(model), **kw}))
    return path


def test_pipeline_default_comes_from_the_config_with_its_threshold_and_hold(tmp_path):
    torch = pytest.importorskip("torch")

    from behavior.ownership import learned
    from behavior.run import run as run_behavior

    torch.manual_seed(0)
    ckpt = tmp_path / "model.pt"
    learned.save_checkpoint(ckpt, learned.OwnershipNet("transformer", CFG["model"], NF), CFG, {})
    pc = _pipeline_yaml(tmp_path, ckpt, min_prob=0.0, switch_hold_s=2.0)
    run_behavior(FIXTURE, tmp_path / "cfg", pipeline_cfg=pc)
    run_behavior(FIXTURE, tmp_path / "flags", ownership_model=ckpt, ownership_threshold=0.0,
                 ownership_switch_hold_s=2.0)  # fmt: skip
    own = tmp_path / "cfg" / "ownership.jsonl"
    assert _owners(own) == _owners(tmp_path / "flags" / "ownership.jsonl")
    run_behavior(FIXTURE, tmp_path / "rules", ownership_model="rules")
    assert _owners(own) != _owners(tmp_path / "rules" / "ownership.jsonl")


def test_pipeline_falls_back_to_the_rules_when_the_configured_model_is_missing(tmp_path):
    from behavior.run import run as run_behavior
    from contracts.validate import validate_file

    pc = _pipeline_yaml(tmp_path, tmp_path / "missing.pt", min_prob=0.3, switch_hold_s=0.5)
    with pytest.warns(UserWarning, match="using the rules"):
        run_behavior(FIXTURE, tmp_path / "fallback", pipeline_cfg=pc)
    run_behavior(FIXTURE, tmp_path / "rules", ownership_model="rules")
    fallback, rules = (tmp_path / d / "ownership.jsonl" for d in ("fallback", "rules"))
    assert _owners(fallback) == _owners(rules)
    validate_file("events", tmp_path / "fallback" / "events.jsonl")


def test_the_explicit_model_flag_fails_loudly_when_the_file_is_missing(tmp_path):
    pytest.importorskip("torch")
    from behavior.run import run as run_behavior

    with pytest.raises(FileNotFoundError):
        run_behavior(FIXTURE, tmp_path, ownership_model=tmp_path / "missing.pt")


def test_switch_hold_keeps_the_owner_until_a_new_top_person_lasts():
    pytest.importorskip("torch")
    from behavior.ownership.learned import _held_column

    ids, hd = [7, 8], {"held": None, "cand": None, "since": 0.0}
    seq = [(0, 0.0), (1, 0.2), (0, 0.4), (1, 0.6), (1, 0.8), (1, 1.0), (1, 1.6), (0, 1.8)]
    got = [ids[_held_column(hd, ids, best, t, 1.0)] for best, t in seq]
    # 8 on top at 0.2 is a wobble; from 0.6 it must last 1 s (switch at 1.6); 7 back at 1.8 waits
    assert got == [7, 7, 7, 7, 7, 7, 8, 8]
    hd = {"held": None, "cand": None, "since": 0.0}
    assert [ids[_held_column(hd, ids, b, t, 0.0)] for b, t in seq] == [ids[b] for b, _ in seq]


def test_switch_hold_zero_is_the_old_behaviour_and_a_hold_removes_switches():
    torch = pytest.importorskip("torch")

    from behavior.ownership import learned

    torch.manual_seed(0)
    net = learned.OwnershipNet("transformer", CFG["model"], NF).eval()
    s = generate_scene(0, 1, SYN, IND)
    old = copy.deepcopy(CFG)
    old["inference"].pop("switch_hold_s", None)

    def owners(cfg):
        frs = learned.compute_ownership(
            s.tracks, net, cfg, RULES, IND["indicators"], thresholds=[0.0]
        )[0.0]
        return [(f.t, o.object_track_id, o.owner_track_id) for f in frs for o in f.objects]

    def switches(rows):
        last, n = {}, 0
        for _, obj, own in rows:
            n += obj in last and own is not None and last[obj] not in (None, own)
            last[obj] = own if own is not None else last.get(obj)
        return n

    zero, held = copy.deepcopy(CFG), copy.deepcopy(CFG)
    zero["inference"]["switch_hold_s"], held["inference"]["switch_hold_s"] = 0.0, 2.0
    assert owners(zero) == owners(old)
    assert switches(owners(held)) < switches(owners(zero))  # 6 vs 41 on this scene
