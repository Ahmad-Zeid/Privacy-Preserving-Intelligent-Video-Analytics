# P1 thinning study on dataset v2: results and the frozen model (validation only)

**Owner:** @HananZ29 (P1). **Date:** 2026-12-11. **Status:** final on val; test not scored.
Design and rule: [p1-design-keypoint-action-model.md](p1-design-keypoint-action-model.md) (D-W4, D-W5);
staged plan: [p1-audit-2026-12-08.md](p1-audit-2026-12-08.md) §5. Config
`configs/actions/thinning_study_v2.yaml`; frozen model `configs/actions/p1_final.yaml`.

## Selected and frozen: ST-GCN, 32 points (3.1 s), no thinning

| | |
|---|---|
| Model | ST-GCN on 17 COCO keypoints, from scratch, no pixels (`configs/actions/stgcn_pose.yaml`) |
| Window | 32 points at 10 fps, centred on the annotated activity; **no thinning** |
| Checkpoints | `runs/study-v2/rtmpose-m-v2/W32-s{0,1,2}/best.pt` (best val epochs 36, 33, 54); `last.pt` kept |
| Val macro-F1 | **0.7235 ± 0.0031** (seeds 0, 1, 2: 0.7217, 0.7271, 0.7218) |
| Data | dataset v2 (split df71769, manifest v2 sha256 69ff8212…), poses `rtmpose-m-v2` (content fingerprint 337339f296268a43); train 22,316, val 5,120 windows |
| Code | `1cce842` (W8-s0, W16-s0, W32-s0 epochs 0–22), `db6824c` (all other runs; W32-s0 resumed at epoch 23). Training code is identical; `db6824c` only fixed how `last.pt` is loaded on a GPU |
| Runs | Kaggle `20261211-113443-thinning-kaggle` (4.1 h on a T4), after `thinning-checks` at `db6824c` (`20261211-094954`) |
| Test | never read: every `metrics.json` has `eval_test: false`, no test poses exist |

Selection followed the pre-registered rule without change. **Screening** (seeds 0–1, every approved
configuration, exploratory) kept the configurations within 2 pooled SE of the best: only W32 base
(margin 0.0074). **Final**: seed 2 for W32 base, then D-W5 over 3 seeds. With one configuration
left, the one-SE step and the `pad_full` tie-break had nothing to separate, so the choice was in
effect made at screening. The design doc's D-W5 text ("every configuration gets seeds 0, 1, 2")
predates the staged plan of the audit (§5), which is what ran.

## Validation macro-F1 by configuration

| Configuration | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Stage |
|---|---|---|---|---|---|
| **W32 base** | 0.7217 | 0.7271 | 0.7218 | **0.7235 ± 0.0031** | final |
| W32 crop | 0.7122 | 0.7120 | — | 0.7121 ± 0.0001 | screening, dropped |
| W16 base | 0.6897 | 0.6990 | — | 0.6944 ± 0.0066 | screening, dropped |
| W16 crop | 0.6831 | 0.6790 | — | 0.6811 ± 0.0029 | screening, dropped |
| W8 base | 0.6086 | 0.6064 | — | 0.6075 ± 0.0016 | screening, dropped |

Probe conditions (same val windows, D-W4), mean over seeds:

| Configuration | original | `pad_full` | `central_k` | `freeze` |
|---|---|---|---|---|
| W32 base (3 seeds) | 0.724 | **0.399** | 0.376 | 0.246 |
| W32 crop | 0.712 | 0.390 | 0.528 | 0.220 |
| W16 base | 0.694 | 0.458 | 0.401 | 0.211 |
| W16 crop | 0.681 | 0.461 | 0.574 | 0.201 |
| W8 base | 0.608 | 0.508 | 0.608 | 0.192 |

## Finding 1: strong degradation on full windows (the deployment proxy)

The selected model falls from **0.724 to 0.399** macro-F1 (−0.325) when every grid point of the
window carries a pose (`pad_full`), as it will on Team 1's tracks, which exist outside the annotated
activity. Per class, W32 base, mean of 3 seeds:

| Accuracy | pick_up | put_down | carry | transfer | enter | exit | sit_down | stand_up |
|---|---|---|---|---|---|---|---|---|
| original | 0.715 | 0.711 | 0.667 | 0.693 | 0.689 | 0.798 | 0.787 | 0.793 |
| `pad_full` | **0.006** | **0.087** | 0.842 | 0.374 | 0.493 | 0.693 | 0.608 | 0.513 |
| `central_k` | 0.725 | 0.767 | 0.010 | 0.000 | 0.166 | 0.370 | 0.612 | 0.722 |
| windows really full in MEVA | n/a | 0.000 | 0.862 | 0.350 | 0.683 | 0.725 | 0.625 | 0.167 |

The short object actions are recognised largely by how few posed frames the window has: given a
full window, pick_up and put_down are almost never predicted (they become carry). `central_k`
shows the mirror image (long classes lose their long pose span). The 37 % agreement between the
model and the count-only rule (count-only macro-F1 0.276 at W32) says the same. This is the main
limitation of the keypoint model and is reported as such; the deployment number itself comes from
the detector-box measurement (audit §7b), not from this proxy.

## Finding 2: crop thinning does not pay off (exploratory, 2 seeds, paired by seed)

| Crop − base (seed 0 / seed 1) | original | `pad_full` | `central_k` | `freeze` |
|---|---|---|---|---|
| W16 | −0.007 / −0.020 | +0.001 / +0.005 | **+0.167 / +0.179** | −0.021 / +0.001 |
| W32 | −0.010 / −0.015 | −0.023 / +0.011 | **+0.143 / +0.169** | −0.036 / −0.009 |

- **Performance:** about −0.013 on the original windows, same sign in all four pairs.
- **Robustness:** large gain when only the central points carry a pose (`central_k`), none on full
  windows (`pad_full`), the condition closest to deployment. Crop teaches the model that short
  actions can have many missing points; it does not teach it to recognise them when nothing is
  missing.
- **Shortcut:** the count-rule agreement hardly moves (W32 0.369 → 0.366; W16 0.322 → 0.305).
- Crop passed its pre-flight on v2 (no new gaps; it narrows the class spread of posed counts at
  W32 from 25 to 18 points), so the result is a genuine negative, not a broken augmentation.

## Finding 3: person size (B1; bins fixed on train before any score)

W32 base, val, seed 2 (n and support); macro-F1 mean of 3 seeds:

| Person height | n | macro-F1 original | macro-F1 `pad_full` | Class mix |
|---|---|---|---|---|
| < 50 px | 611 | **0.239** | 0.163 | 515 of 611 are enter/exit |
| 50–100 px | 757 | 0.640 | 0.367 | 493 of 757 are enter/exit |
| 100–200 px | 2,050 | 0.766 | 0.403 | all classes |
| ≥ 200 px | 1,702 | 0.782 | 0.470 | all classes |

Accuracy falls with size (seed 2: 0.802, 0.767, 0.745, 0.411 from large to small). Small people
are mostly enter/exit at doorways, so size and class are confounded: the < 50 px bin should be read
with its class support, not as a pure size effect. One empty-skeleton window (carry) abstained.

## Integrity
- Every run folder (11) holds `best.pt`, `last.pt`, `train_log.jsonl` (60 epochs, each once),
  `val_probs.npz`, `metrics.json`, `study_v2.json`, `config.yaml`; no partial files.
- W32-s0 was interrupted at epoch 22 (12 h Kaggle limit) and resumed from `last.pt` at epoch 23
  (`resuming … after epoch 22 (best val macro-F1 0.7069)`), after the GPU resume fix `db6824c`.
  Two failed launches wrote nothing into run folders (one refused by the run lock, one stopped by
  the resume bug before any epoch).
- W&B runs are offline (`DATA_ROOT/wandb`); sync with `wandb sync --project faceblind-va`.

## Figures (val only; `behavior/actions/study_report.py`, from the runs' own files)

![Configurations](figures/p1_fig1_configurations.png)
![Per class, full windows](figures/p1_fig2_full_windows_per_class.png)
![Person height](figures/p1_fig3_person_height.png)
![Crop trade-off](figures/p1_fig4_crop_tradeoff.png)

Regenerate: `figures(<study folder>, docs/results/figures)` on a local copy of the study's
`W*-s*/study_v2.json` files (Drive `runs/study-v2/rtmpose-m-v2`).

## Verification on the real val files (2026-12-11)
- `study_report.verify_runs` on `W32-s{0,1,2}` (Drive copies of `val_probs.npz`, `metrics.json`,
  `study_v2.json`): every reported number recomputed from the stored probabilities matches exactly
  (macro-F1, accuracy, per class, confusion matrix, per height bin, empty-window abstentions);
  probabilities sum to 1; 5,120 unique val windows; the three seeds scored the same windows with
  the same labels; no test file and `eval_test: false` in each. Best epochs 36, 33, 54 agree in
  `metrics.json` and `study_v2.json` for all 11 runs.
- Event engine with the frozen model (`python -m behavior.run TRACKS --out-dir OUT --actions-model
  W32-s0/best.pt`): the checkpoint loads in `behavior.actions.predict`, scores every person from the
  keypoints in `tracks.jsonl`, and its probabilities reach `events.jsonl` evidence
  (`action:put_down` on `abandoned_object` / `unattended_object`); `tracks`, `ownership` and
  `events` pass `contracts.validate`. Checked on the contract fixture and on a 30 s synthetic
  owner-walks-off scene (2 events, both correct). The action scores there are not meaningful (a
  synthetic person standing still); on real tracks expect put_down ≈ 0 on full windows (Finding 1).

## What is still open (P1)
1. Decision 0010: approved by @HananZ29; waiting for @mms161, @Tia-Charaf, @nour-sakr and Team 1
   (table in the decision). Its rule 1 also requires the fusion weight to be chosen on val and
   committed before test poses are extracted: run `SEQUENCE = "fusion"` on Mariam's val files, commit
   the printed `frozen_fusion_weights` block. Test poses and scores are refused until both hold.
2. Test, once: `SEQUENCE = "test-poses"`, then `"final-eval"` (`hz-test-poses`, `hz-final-eval`):
   val re-check of the three checkpoints, test per seed and mean ± SD, per class, per height bin,
   per site, without the hand-picked clips, clip-bootstrap 95 % intervals.
3. Fusion and the four-model table (C1–C3): set `p2_runs` in `p1_final.yaml` to P2's folders, then
   `SEQUENCE = "fusion"` (`hz-fusion`): val alignment check at once, fusion on test from the saved
   probabilities after `final-eval`.
4. Event results (D5, D6): need golden event truth as `events.jsonl` (Nour), the MEVA val
   ground-truth tracks run with Tia's scorer (`meva_pairs` → `behavior.run` → `evaluation.team2.score`),
   and Team 1's system tracks; the detector-box measurement (§7b) needs Team 1 tracks on MEVA val.
