# P1 on real data: Team 1's predicted tracks on 9 MEVA validation clips (2026-12-13)

This is the first run of Team 2's stage on Team 1's system tracks. All clips are **validation**
(V01–V09 of `docs/integration/team2-required-tracks.md`); `check_validation_only` refuses test and
golden clips. Nothing was trained or tuned on these results; every threshold is the one already
frozen (`configs/indicators.yaml`, `configs/ownership/pipeline.yaml`, `configs/actions/p1_final.yaml`).

## Inputs

| Input | Provenance |
|---|---|
| Team 1 tracks | Drive `faceblind-va/data/tracks/team1/20261212-133f92b/val/<clip>/tracks.jsonl`, 9 / 9 requested clips. `run.json`: commit 133f92b; RF-DETR-M fine-tuned (sha256 5c7b1b2d…), threshold 0.2; ByteTrack with stitching; re-ID disabled; RTMPose-m body7 192×256, keypoint threshold 0.3 (the same pose model and settings as P1); 10 fps |
| Ground truth | MEVA `activities.yml`, `types.yml`, `geom.yml` for the 9 clips (activities identical to the copy used for split v2) |
| Action model | W32-s0 `best.pt` (sha256 4e99f121…, frozen) |
| Ownership | rules (`behavior/ownership/rules.py`) and P3's pair transformer `transformer-s0/model.pt` (sha256 cc3e8fd1…; threshold 0.3, switch hold 0.5 s), loaded by path, so a failed load stops the run instead of falling back. Runs used `-W error::UserWarning`; no fallback warning appeared |
| Code | `evaluation/team2/meva_events.py` and `track_shift.py`, committed with this document; the runs are stamped a01e56c because these files were not yet committed; only the plotting function was added after the runs |

Commands:

```bash
uv run --extra behavior python -W error::UserWarning -m evaluation.team2.meva_events \
  --ann-dir ANN --pred-tracks TEAM1/val --out OUT/events \
  --actions-model $DATA_ROOT/runs/study-v2/rtmpose-m-v2/W32-s0/best.pt
uv run --extra behavior python -m evaluation.team2.track_shift --pred-tracks TEAM1/val \
  --gt-tracks OUT/events/gt_tracks --model .../W32-s0/best.pt --val-probs .../W32-s0/val_probs.npz \
  --out OUT/shift --figures
```

## 1. Contract and quality checks (all 9 clips)

- `contracts.validate tracks`: **OK on all 9** (3,000–3,004 frames each).
- Timing:
  - time step 0.1 s, no gap over 0.15 s;
  - frame / `t` mismatch 0;
  - no duplicate track ID inside a frame.
- **Every person box carries 17 keypoints** (100 %), so the keypoint model always has input.
- Mean keypoint confidence by clip:
  - 0.27–0.30 on the far-camera school clips (G328, G424, G299);
  - 0.50–0.64 elsewhere.
- **Fragmented bag tracks.** Median bag-track lengths are 0.3–5 s (e.g. G638 backpacks 1.0 s).
  The engine's 3 s gap bridging (`max_track_gap_s`) exists for this.

## 2. Boxes against MEVA ground truth (one-to-one, IoU ≥ 0.5, every sampled frame)

| | Value |
|---|---|
| Person recall | 22,256 / 36,857 = **0.60** |
| Person recall by box height | < 50 px **0.34** (n 15,207); 50–100 px 0.71; 100–200 px 0.83; ≥ 200 px 0.92 |
| Team 1 track IDs per MEVA person | 1.0–3.1 per clip (G424 15-45: 2.67, 101 ID switches) |
| Keypoints on matched persons | 100 % |
| Bag recall | 51 / 454 = 0.11 |

**Precision is not reported as a result.** MEVA labels only the people and objects that take part
in an annotated activity, so an unlabeled bystander or bag counts as a false positive. Measured
"precision" is 0.08–0.66 for persons and ≈ 0 for bags (28,807 predicted bag boxes, 454 labeled):
those numbers mix detector errors with missing labels.

Figure: `team1_person_recall_by_height.png`.

## 3. Detector-box shift of the keypoint model (audit §7b)

Same model (W32-s0), same 110 val windows of these clips, same window end:
- **MEVA box:** poses from MEVA's box, the saved val probabilities.
- **Team 1 track:** poses from the Team 1 track that follows the window's actor (IoU ≥ 0.5 on
  ≥ 50 % of the actor's frames).

| | Windows | Macro-F1, MEVA box | Macro-F1, Team 1 track |
|---|---|---|---|
| Windows a Team 1 track follows | 64 / 110 | 0.740 | **0.502** |
| All windows (no track = wrong) | 110 | 0.650 | **0.387** |

- **Drop on paired windows:** 0.238 (clip-bootstrap 95 % CI 0.070–0.369).
- **Agreement on paired windows:** 0.50.
- **Not paired:** 46 windows have no track following the actor. Most come from the far-camera
  school clips: G424 15-00, 0 of 10 paired; G424 15-45, 1 of 16.
- **Small sample:** 9 clips, 110 windows. The interval is wide.
- **Two compounding losses:** the detector misses small people (recall 0.34 under 50 px), and
  where it does track them, its poses move the model away from what it saw in training (poses from
  MEVA boxes).

Figure: `detector_box_shift.png`.

## 4. The integrated pipeline on real tracks

`behavior.run` ran with W32-s0 and with each ownership model: 9 clips × 2 track sources ×
2 ownership models, 36 runs, every output contract-valid.

**Action scores:**
- With Team 1 tracks, every event carries W32 action scores (7 / 7 events with rules, 49 / 49 with
  the transformer).
- MEVA-box tracks have no keypoints, so their events have none.

**Not exercised here:**
- **RGB fusion in the pipeline.** It needs P2's per-person RGB scores on these tracks, which were
  not delivered. `--rgb-scores` stays tested on synthetic data only.
- **The three zone indicators.** MEVA cameras have no zone files, so left-in-zone, restricted-zone
  entry and loitering produce nothing on real data. They are checked only on synthetic scenes
  (`event_scenarios`).

### Events against MEVA labels (D5 / D6 on validation)

**True events** are MEVA activities mapped in `configs/meva_eval.yaml`:
- person_transfers_object → handoff: **6**;
- person_steals_object → taken_by_non_owner: **1**;
- person_abandons_package → abandoned_object: **0** in these clips.

Tolerance ±2 s. Intervals are Wilson 95 %.

| Tracks / ownership | Handoff TP / pred / true | Taken by non-owner TP / pred / true | Abandoned pred (no labels) | Unattended pred (no MEVA label type) |
|---|---|---|---|---|
| MEVA boxes / rules | 0 / 2 / 6 | 0 / 1 / 1 | 0 | 0 |
| MEVA boxes / transformer | **1 / 2 / 6** (R 0.17, CI 0.03–0.56) | 0 / 0 / 1 | 0 | 0 |
| Team 1 / rules | 0 / 1 / 6 | **1 / 2 / 1** | 2 | 2 |
| Team 1 / transformer | 0 / 2 / 6 | **1 / 6 / 1** | 30 | 15 |

**Read with care:**
- **7 true events in total.** These are failure-case studies, not accuracy estimates. P3's
  handoff number on all 265 val clips with MEVA boxes stays the reference D5 figure (transformer F1
  0.435, rules 0.38, `team2-ownership.md`).
- **Abandoned and unattended predictions have no ground truth.** MEVA has 1 abandon label in 1,217
  local clips and no unattended labels. They are reported, not scored as wrong.
- **On Team 1's tracks, the transformer produces many more object events than the rules** (30
  abandoned, 15 unattended). This follows from the fragmented bag tracks (§1): about 28,800
  predicted bag boxes, mostly short tracks that appear static and unowned. On MEVA boxes the same
  model raises none.

**Failure cases:**
- **Handoffs missed by every configuration:** G424 15-00 at 144.6 s, G341 at 180.0 s, G638 at
  133.5 / 141.9 / 192.1 s. On Team 1's tracks the nearest scored event is a taken_by_non_owner
  2.0 s after G638 133.5 s: the exchange was seen, but the giver's ownership was not.
- **MEVA's steal at G331 206.9 s:**
  - Team 1 + both ownership models: found as taken_by_non_owner (TP).
  - MEVA boxes + transformer: reported as a handoff at 209.2 s (outside the ±2 s tolerance for
    the steal), with "receiver moved the object alone" as the confirmation.
  - Without a view of consent, a steal and a handoff look alike in boxes. This is the
    observability limit already noted in `p1-traceability.md`.

## 5. Throughput of Team 2's stage (CPU)

Largest clip (G331: 300 s of video, 3,004 frames, 16,009 person boxes), laptop CPU (4 torch threads)
(Intel64 Family 6 Model 140), torch 2.15 CPU, one run each (`outputs/p1-throughput/throughput.json`):

| Configuration | Wall time | Real-time factor | ms / frame |
|---|---|---|---|
| Rules ownership, no action model | 1.5 s | 203× | 0.5 |
| Rules + W32 action scores | 13.7 s | 22× | 4.6 |
| Transformer + W32 (pipeline default) | 20.1 s | **15×** | 6.7 |

- Team 2's stage is not the bottleneck: it runs 15× faster than real time on a laptop CPU.
- Detection, pose and tracking (Team 1) are measured by Team 1.
- The RGB model's per-person cost is not measured, because P2's per-person scorer was not
  delivered.

## Limitations

- **Small sample:** 9 clips, 110 action windows, 7 labeled events, all validation. These measure
  the shift and expose failure modes; they are not final event accuracy.
- **MEVA labels:**
  - Only 3 of the 7 indicator types have a MEVA counterpart.
  - Abandon is almost never labeled.
  - Box precision cannot be measured against MEVA's partial person / bag labels.
- **Team 1 tracks have re-ID disabled (`run.json`).** A later Team 1 change (07a81d1, stitching
  that cuts identity swaps) is not in these tracks.
- **Golden event labels (Golden C) do not exist yet,** so D6 on the held-out golden clips is not
  scored.
