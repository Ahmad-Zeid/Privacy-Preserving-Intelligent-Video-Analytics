# P1 evidence report: after the audit

Branch `hanan/event-engine`. Companion to [audit-report.md](audit-report.md), which records the
findings **before** any correction. This report covers what was corrected, what was verified and
how, the actual test results, and what remains blocked. **No training on real data has been run**,
and no result below is a model score on MEVA.

## 1. Milestones

| Milestone | Status | Meaning here |
|---|---|---|
| **Implementation complete** | **Yes** | Code for pose extraction, both ST-GCN configs, training/evaluation, size ablation, fusion, the 7-indicator engine and pipeline integration exists and passes 71 tests. |
| **Experiment ready** | **Partly** | Procedures are validated on synthetic data. Blocked on P2's manifest, split and class list (BLOCKED), and P2's RGB predictions for fusion. |
| **Experiment complete** | **No** | No training on MEVA has been executed. |
| **Integration complete** | **No** | The engine runs inside `behavior.run` and on the contract fixtures; the shared pipeline has not been run and scored on the golden set (needs P3's scorer and golden set). |

## 2. Corrections made (P1 scope only)

| # | Audit finding | Correction | Files | Regression test |
|---|---|---|---|---|
| 1 | Object chosen from the label's own activity (leakage) | Manifest now gives **all** objects per frame (`object_candidates`) plus `object_source`. The object is picked label-free by `select_object` (nearest within 1.5 m), the same function as in deployment. A manifest with `object_boxes` is refused. `gt_all_objects` results are labelled "GT-object assisted". | `pose_extract.py`, `windows.py`, `dataset.py` | `test_object_selection_is_label_free_nearest_within_range`, `test_manifest_refuses_label_linked_objects` |
| 2 | Train/deploy window mismatch | One `build_window` for both paths: 32 grid points at 10 fps from timestamps; dropped frames stay as gaps; training windows lie inside the activity (random in train, centred in eval); fps checked against Team 1's `sample_fps`. | `windows.py`, `dataset.py`, `predict.py`, `pose_extract.py` | `test_training_and_deployment_paths_give_identical_tensors[pose, pose_object]`, `test_window_uses_timestamps_and_keeps_dropped_frames_as_gaps`, `test_action_model_scores_tracks_with_dropped_frames`, `test_pose_extract_writes_timestamps_and_resumes` |
| 3 | Pose-only experiment not separate; extension was the default | Two configs: `stgcn_pose.yaml` (**required**, 17-node graph) and `stgcn_pose_object.yaml` (extension, 19 nodes), differing only in `run_name` and `object_nodes`. Each trains from scratch. | `configs/actions/`, `graph.py`, `stgcn.py` | `test_pose_and_pose_object_configs_differ_only_in_object_nodes`, `test_pose_only_model_never_sees_object_information`, `test_each_configuration_trains_from_scratch[pose, pose_object]` (asserts 3×17 vs 3×19 input BN) |
| 4 | Macro-F1 inflated | Macro-F1 over classes in y_true ∪ y_pred (scikit-learn's value). | `metrics.py` | `test_macro_f1_counts_predictions_into_absent_classes` (0.333, was 0.667) |
| 5 | Unattended fired while the object was carried away | Requires an owned object that is **untouched** and **still** (`still_max_motion_m`); runs are cut where it moves. | `ownership_rules.py`, `common.py` | `test_unattended_ends_when_someone_picks_the_object_up`, `test_owner_returning_ends_unattended` |
| 6 | Handoff without transfer evidence | Handoff = joint contact ≥ 0.5 s **and** confirmation within `confirm_window_s` (ownership moves to the receiver, or the receiver moves the object alone ≥ 0.5 m). Otherwise no event. | `transfer_rules.py`, `indicators.yaml` | `test_joint_contact_without_transfer_is_not_a_handoff`, `test_handoff_needs_joint_contact_then_confirmed_transfer`, `test_handoff_confirmed_by_ownership_change` |
| 7 | Taken-by-non-owner lost when ownership switched | Uses the **owner before contact began** (latest owner ≠ the person). | `transfer_rules.py` | `test_taken_survives_an_ownership_switch_to_the_taker` |
| 8 | Abandoned merged incidents across long gaps | Engine uses its own rule: gaps > `max_gap_s` split runs; the start is the observed start of the unattended stretch, not a fixed offset. (`abandoned.py` is kept for the skeleton test but no longer used by the engine.) | `ownership_rules.py`, `engine.py` | `test_long_object_absence_is_not_counted_as_unattended_time`, `test_brief_object_occlusion_keeps_one_event` |
| 9 | Augmentation RNG shared across workers | Per-item RNG drawn from torch's per-worker-seeded generator; DataLoader generator seeded. | `dataset.py`, `train.py` | covered by the training tests (deterministic setup) |
| 10 | Fusion lacked guards | Checks class order, probability rows, matching labels and **same window** (`window_ends` within 0.05 s); counts dropped samples; single models are scored on the same matched samples. | `fusion.py`, `train.py` | `test_fusion_weight_and_guards` |
| 11 | Incomplete reproducibility record | `metrics.json` now holds commit + dirty flag, dataset fingerprint, pose models and object sources found, split leakage report, Python/torch/numpy versions, device, the full config (also saved as `config.yaml`), confusion matrix and support. W&B artifact includes all three files. | `train.py` | `test_each_configuration_trains_from_scratch` |
| 12 | Size ablation incomplete | Per bin: n, accuracy, macro-F1 (n ≥ 20) and class support. Height = median box height in original pixels over the evaluation window. | `metrics.py`, `dataset.py` | `test_size_breakdown_reports_support_and_class_mix` |
| 13 | Split leakage unchecked | `split_report` flags videos in several splits and overlapping cross-split windows. It runs on extraction, in every training run, and as a CLI (`--check-split-only`). It **validates only**; P1 does not re-split. | `pose_extract.py`, `train.py` | `test_split_report_flags_shared_videos_and_overlaps` |
| 14 | Zone entry and video-end semantics | `entry_observed` flag; `ongoing_at_video_end` flag on any event still true at the end. | `zone_rules.py`, `engine.py` | `test_zone_entry_exit_reentry_and_unobserved_entry`, `test_event_still_running_at_video_end_is_flagged` |
| 15 | Zone/video resolution not checked | Warning when tracks exceed the zone file's `image_size`. | `zones.py`, `engine.py` | `test_zone_resolution_mismatch_warns` |
| 16 | Literature review labels and claims | Preprints, reports and the workshop relabelled; unverified details flagged †; universal negative softened; ST-GCN partitioning caveat added. | `docs/background/team2-literature-review.md` | (manual) |

Removed: `put_down_action_boost` in `indicators.yaml`, which no code ever implemented. Action
support is the generic `supporting_actions` evidence.

**Probe re-run after the fixes** (same scenes as audit §5):
```
(a) taken_by_non_owner [3, 1] 14.0 24.9   # unattended no longer runs through the pickup
(b) handoff without transfer: []
(c) taken when owner switches to taker: [('taken_by_non_owner', [3, 1])]
(e) macro_f1 ours: 0.333  sklearn: 0.333
(g) [('restricted_zone_entry', 0.0)]       # still emitted, now with entry_observed = false
```

## 3. Verified without change (with evidence)
- **Graph convolution is genuine:** spatial aggregation over a normalised adjacency × learnable edge
  importance (`stgcn.py` `GraphConv`), then a (9×1) temporal conv, a residual, and a global average
  over T and V. Uses ST-GCN's single "uniform" partition (now documented).
- **COCO-17 order and topology:** 19 edges over joints 0–16; flip swaps the 8 L/R pairs (tested).
- **Same RTMPose and threshold as Team 1:** `pose_extract.rtmpose_fn` reads `privacy.pose_model` and
  `pose_input_size` from `configs/perception.yaml`, like `perception/privacy/head_blur.py`. rtmlib's
  default COCO-17 output is used on both sides. The keypoint threshold equals Team 1's
  `keypoint_threshold` (tested). Scores are raw SimCC maxima on both sides.
- **Coordinates:** original-resolution pixels on both sides (`perception/run.py` clips to the frame
  size; MEVA boxes are video pixels).
- **Training loop:** train-only fitting, `train()`/`eval()` modes, checkpoint by val macro-F1, test
  scored once after selection, class weights from train only.

## 4. Event indicators (operational definitions)

All thresholds live in `configs/indicators.yaml` and zones in `configs/zones/<camera>.yaml`; nothing is
hard-coded. Shared defaults: `max_gap_s` 1.0 (longer gaps end a condition: missing data is never
counted as time), `contact_overlap` 0.3. Every event carries `evidence.rule`, the numbers that fired
it, `ongoing_at_video_end` when applicable, and `model_scores` for supporting actions when an action
model is given.

| Indicator | Inputs | Trigger | Start / end | Confidence | Limitations |
|---|---|---|---|---|---|
| unattended_object | ownership states, tracks | owned object, state unattended/abandoned, nobody touching, still (≤ `still_max_motion_m`), for ≥ `min_duration_s` | first / last observation satisfying it | duration / (2 × min) | needs a known owner; the "away" distance comes from the ownership model |
| abandoned_object | same | as above while state = abandoned | start of the surrounding unattended stretch / last abandoned observation | duration / (2 × min) | the abandoned timing is the ownership model's |
| object_left_in_zone | base rule + zones | base rule (unattended) with the resting point inside a selected zone | as base rule | as base rule | zone checked at the resting point only |
| handoff | ownership, tracks | owner-before-contact and receiver touch together ≥ `min_contact_overlap_s`, then confirmed within `confirm_window_s` (ownership → receiver, or receiver moves it ≥ `min_object_motion_m` alone) | joint contact start / confirmation | joint contact / (2 × min) | contact is a 2D box proxy; consent cannot be inferred |
| taken_by_non_owner | ownership, tracks | non-owner touches without the owner for ≥ `min_contact_and_comotion_s` and moves it ≥ `min_object_motion_m`; no prior confirmed handoff to them | first / last such contact | contact / (2 × min) | a visual description, not theft; unknown owner → no event |
| restricted_zone_entry | tracks, zones | foot point inside a restricted polygon | entry / exit (re-entry after > `max_gap_s` is new) | mean detection score | `entry_observed=false` when inside at first sight |
| loitering | tracks, zones | inside a zone ≥ `min_duration_s` | first / last inside | duration / (2 × min) | single camera; no re-ID across track breaks |

Fragmented tracks (a new ID for the same object or person) restart every condition. Fixing that is
Team 1's tracker/re-ID work.

## 5. Tests executed (actual results, Nov 29, 2026)

| Environment | Command | Result |
|---|---|---|
| Local, `behavior` extra (torch 2.15.0+cpu, rtmlib 0.0.16, OpenCV) | `uv run pytest -q` | **71 passed** |
| CI-equivalent: fresh `uv sync --locked`, core only, no torch | `uv run pytest -q -rs` | **65 passed, 6 skipped** (torch/cv2 tests skip by design) |
| Lint / format | `uv run ruff check .`; `uv run ruff format --check .` | all checks passed; 85 files formatted |
| Lock file | `uv lock --check` | consistent |
| Behavior CLI on the contract fixture | `python -m behavior.run contracts/fixtures/tracks.sample.jsonl --out-dir outputs/sample --zones configs/zones/example_cam.yaml` then `python -m contracts.validate events ...` | runs; valid; 0 events (0.6 s fixture, expected) |
| Split checker CLI | `python -m behavior.actions.pose_extract M --check-split-only` on a 2-row manifest sharing a video | reports the shared video and the overlapping pair |
| Notebook | Python cells parsed (shell lines replaced), no stored outputs | parses; **not executed** (needs Colab, Drive and P2 data) |

Test counts (`pytest --collect-only`): `tests/test_actions.py` 17 functions / 19 cases, `tests/test_event_engine.py` 32,
plus the pre-existing suites.

## 6. Commands

```bash
# setup (once)
uv sync --extra behavior

# 0. validate P2's manifest: format, label-free objects, split leakage
uv run python -m behavior.actions.pose_extract $DATA_ROOT/meva/windows.jsonl --check-split-only

# 1. pose extraction (resumable)
uv run python -m behavior.actions.pose_extract $DATA_ROOT/meva/windows.jsonl \
    --data-root $DATA_ROOT --out-dir $DATA_ROOT/poses/rtmpose-m [--device cuda]

# 2. training + evaluation (one seed each; add --wandb for the report)
uv run python -m behavior.actions.train --config configs/actions/stgcn_pose.yaml \
    --pose-dir $DATA_ROOT/poses/rtmpose-m --out-dir $DATA_ROOT/runs/stgcn_pose-s0 --seed 0 --wandb
uv run python -m behavior.actions.train --config configs/actions/stgcn_pose_object.yaml \
    --pose-dir $DATA_ROOT/poses/rtmpose-m --out-dir $DATA_ROOT/runs/stgcn_pose_object-s0 --seed 0 --wandb
#    -> metrics.json: macro-F1, per-class accuracy, support, confusion matrix,
#       by_person_height (the size ablation), plus the reproducibility record

# 3. late fusion with P2's RGB run (needs P2's val/test_probs.npz in the same format)
uv run python -m behavior.actions.fusion --a $DATA_ROOT/runs/stgcn_pose-s0 \
    --b $DATA_ROOT/runs/mvitv2-s0 --out $DATA_ROOT/runs/fusion-s0

# 4. event engine (optionally with zones and the action model)
uv run python -m behavior.run TRACKS.jsonl --out-dir OUT/ \
    [--zones configs/zones/<camera_id>.yaml] [--actions-model $DATA_ROOT/runs/stgcn_pose-s0/best.pt]
uv run python -m contracts.validate events OUT/events.jsonl

# checks
uv run pytest -q && uv run ruff check . && uv run ruff format --check .
```

Colab: `notebooks/team2/hz-pose.ipynb` runs steps 0–3 in order.

## 7. What can run now, and what is blocked

**Runs now:** all tests; the event engine on any `tracks.jsonl` (fixtures, Team 1's off-the-shelf
tracks, MEVA ground-truth tracks once converted); pose extraction and training on any manifest in
the documented format.

| Blocked item | Owner | Needed |
|---|---|---|
| Pose extraction / training on MEVA | **P2** | `windows.jsonl` per `pose_extract.py`: 10 fps frames, `object_candidates` from a label-free source, `object_source`, frozen split. |
| Final classes; single vs multi-label | **P2** | Replace the provisional list in both configs (they must stay identical). |
| Fusion | **P2** | RGB `val/test_probs.npz` with the same `sample_ids`, class order and `window_ends`, i.e. the same centred 3.1 s evaluation window. |
| Pose + Object deployment numbers | **P2 + Team 1** | Detector-based object candidates for the MEVA clips (`object_source: detector`). |
| Golden set, development set, event scorer, end-to-end F1 | **P3** | `evaluation/team2/`; thresholds tuned only on the development set, never the golden set. |
| Ownership semantics | **P3** | Confirm the engine's assumption: ownership may switch on pickup; the engine keeps the pre-contact owner. |
| Dashboard text for zone/loitering events | **Team 1** | `serving/pipeline/render.py:77` prints "bag … (owner …)" for every type. |
| `video_id → camera_id → zones` | **Team 1** | Needed to pass `--zones` in the API. |

## 8. Changes that need review by others
- `configs/indicators.yaml` (**joint, Team 1 reviewer**): new keys `max_gap_s`, `contact_overlap`,
  `action_window_s`, `still_max_motion_m`, `confirm_window_s`, `min_object_motion_m`,
  `supporting_actions`, `zone_kinds`; removed the unused `put_down_action_boost`.
- `pyproject.toml`/`uv.lock` (**joint**): `rtmlib`, `opencv-python-headless` added to the `behavior` extra.
- **Manifest format** (P1↔P2 interface): `object_candidates` + `object_source` replace `object_boxes`.
- **Probability file format** (P1↔P2 interface): `sample_ids`, `window_ends`, `probs`, `labels`, `classes`.
- **No contract change:** events still validate against `contracts/schemas.py` v0.1. New information
  goes in `evidence.values` / `evidence.model_scores`, which the schema leaves free-form.

## 9. Remaining limitations
- Contact is a 2D box-overlap proxy, not hand contact. The confidence formula is a heuristic and is
  not calibrated.
- Metres are estimated from person box height (1.7 m), with no camera calibration.
- The `gt_all_objects` source is partly label-linked; Pose + Object numbers with it are not
  deployment numbers.
- Single-label formulation pending P2. The size bins are fixed a priori, and size is not separated
  from pose reliability beyond reporting both class support and per-bin results.
- Seeds make runs repeatable for a fixed worker count and device; GPU kernels can still differ
  slightly (cuDNN non-determinism not disabled, to keep training fast).
