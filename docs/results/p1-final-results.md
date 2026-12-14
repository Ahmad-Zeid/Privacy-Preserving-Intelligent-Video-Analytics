# P1 final results: appearance-free action recognition and its place in the behaviour pipeline

Owner: @HananZ29 (Team 2, P1). Status on 2026-12-14. Every number below is traced to a file and a commit.
- "val" = validation split v2.
- "golden" = decision 0008's held-out event clips.
- "test" = the action test split, scored **once** on 2026-12-14 (§4b).
  - Decision 0010 is Proposed, so the run is P1's independent evaluation
    ([p1-independent-evaluation.md](p1-independent-evaluation.md)), not yet the team's official test
    result: Kaggle `final-eval-independent` at `c4ac74a`, run `results/p1-independent/20261214-075550`.
  - Two earlier launches stopped before scoring anything
    ([p1-independent-launches.md](p1-independent-launches.md)).
  - Nothing was selected or changed after test was read. Detailed results: [p1-thinning-study-v2.md](p1-thinning-study-v2.md)
(model selection), [p1-val-comparison.md](p1-val-comparison.md) (models and fusion),
[p1-real-data-validation.md](p1-real-data-validation.md) (Team 1 tracks), [p1-golden-events.md](p1-golden-events.md)
(golden events). Status per requirement: [p1-traceability.md](p1-traceability.md).

## 1. Questions

1. How well can actions be recognised from **body keypoints alone**, with no pixels, compared with an RGB
   model on head-blurred video? (the privacy–utility gap)
2. Where does the gap come from? Specifically, person size, temporal window, and class.
3. Does keypoint + RGB late fusion beat the best single model?
4. What changes when the keypoints come from Team 1's detector and tracker instead of annotated boxes?
5. Does the integrated pipeline (tracks → actions → ownership → 7 indicators) find real events?

## 2. Data and protocol

- **Data:** MEVA, 8 classes in P2's order: pick_up, put_down, carry, transfer, enter, exit, sit_down,
  stand_up.
  - Split v2 by recording date and start hour (P2's split, actor fix of the 2026-12-08 audit).
  - Manifest v2 sha256 `69ff8212…`, the same in `data_gate.yaml`.
- **Windows:** one per labelled actor and activity.
  - Train ≈ 22.3k windows (P2: 22,319); a window whose skeleton is empty is dropped (`train_dropped`
    in each run's `study_v2.json`: 1 for W32-s0). Val: 5,120 windows from 265 clips.
  - Test: 5,463 windows from 200 clips, untouched until the one scoring run (§4b).
  - Train and val contain no golden clip (decision 0010 context).
- **Poses:** RTMPose-m body7 (rtmlib), 192×256, keypoint threshold 0.3, sampled at 10 fps. These are
  Team 1's settings; Team 1's run `133f92b` uses the same model and parameters.
- **Selection** on val only. Test and golden were never read for selection: `eval_test: false` in every
  `metrics.json`. The fusion weight was frozen and committed before any test extraction (`a01e56c`,
  decision 0010 rule 1).
- **Uncertainty:**
  - 95 % intervals come from a clip-level bootstrap (265 val clips resampled, 2,000 draws), because
    windows of one clip are correlated.
  - Seed spread is reported separately, as the SD over 3 training seeds.
  - The two are different quantities and are never added together.

## 3. Model

- **Architecture:** ST-GCN on the 17-joint COCO skeleton.
  - Channels 64-64-128-128-256-256, temporal kernel 9, dropout 0.1.
  - Trained from scratch; it sees no pixels and no object information (`object_nodes: false`).
- **Training:** 60 epochs, AdamW lr 1e-3 with a cosine schedule, weight decay 5e-4, batch 64, class-weighted loss (train
  frequencies), flip and scale augmentation. Config: `configs/actions/stgcn_pose.yaml`.
- **Selected configuration:** W32 base, a window of 32 grid points at 10 fps (3.1 s).
  - Seeds 0, 1, 2; best val epochs 36, 33, 54.
  - Code `db6824c` (W32-s0 epochs 0–22 at `1cce842`; the training code is identical).
  - Checkpoints `runs/study-v2/rtmpose-m-v2/W32-s{0,1,2}/best.pt`, on Drive only.

| Window study (val macro-F1) | Seeds | Mean ± SD |
|---|---|---|
| W8 base | 2 | 0.6075 ± 0.0016 |
| W16 base | 2 | 0.6944 ± 0.0066 |
| W16 crop | 2 | 0.6811 ± 0.0029 |
| W32 crop | 2 | 0.7121 ± 0.0001 |
| **W32 base** | 3 | **0.7235 ± 0.0031** |

Longer windows help, and cropping never helps (`p1_fig1_configurations.png`).

## 4. Results on val (5,120 windows, 265 clips)

| Model | Macro-F1 | 95 % CI (clip bootstrap) | Accuracy |
|---|---|---|---|
| Keypoint ST-GCN W32 (3 seeds) | 0.7235 ± 0.0031 (seed SD) | s0: 0.683–0.743 | 0.734 |
| RGB MViTv2-S, heads blurred (P2, 1 run) | 0.8398 | 0.816–0.853 | 0.871 |
| Late fusion, w = 0.5 (3 seeds) | 0.8574 ± 0.0012 | ≈ 0.83–0.87 | 0.884 |
| RGB MViTv2-S, **no blur**, 4 epochs (P2, reported) | 0.863 | — | 0.890 |
| RGB MViTv2-S, blurred, 4 epochs (P2, reported) | 0.837 | — | 0.867 |
| Qwen3-VL-4B zero-shot (P2) | balanced 400-window sample only: see below | | |

All numbers were recomputed from the saved `val_probs.npz` of each model by
`evaluation/team2/p1_final_figures.py`. They match the reported values to 4 decimals (keypoint
0.7217 / 0.7271 / 0.7218; RGB 0.8398; fusion 0.8573 / 0.8586 / 0.8562).

- **Privacy ladder (P2's split-v2 runs, `p2-mvit-actions.md` on `mariam/mvit-actions` @ d9c4b41):**
  removing the face costs RGB 0.026 (0.863 → 0.837, same 4-epoch schedule, one seed each); removing all
  appearance costs another 0.116 (blurred RGB 0.840 → keypoint 0.724). The two P2 rows above are
  P2's reported numbers: only the final blurred model's `val_probs.npz` is shared, so they are not
  recomputed here, and with one seed per arm the 0.026 has no interval.
- **Privacy–utility gap:** RGB − keypoint = **+0.118** (paired clip bootstrap, 0.102–0.141; seeds s1
  +0.113, s2 +0.118).
- **Fusion beats the best single model:** fusion − RGB = **+0.017** (0.007–0.026), out-of-fold.
  - The weight was chosen on 4 of 5 clip folds and scored on the fifth.
  - It came out at 0.5 in every fold for every seed, so the in-sample and out-of-fold scores are equal.
  - The curve is flat to the RGB side and drops fast towards keypoint-only
    (`p1_fusion_weight_sensitivity.png`), so 0.5 sits at the edge of a plateau. On test the weight is
    fixed, not re-chosen.
- **Seed vs sampling uncertainty:** the seed SD (0.003) is about 20× smaller than the width of the clip
  bootstrap interval (≈ 0.06). Results are limited by the number of val clips, not by training noise.

**All four models on P2's balanced Qwen3-VL sample** (400 val windows, 50 per class, P2's
`qwen3vl-v2-bal50`, delivered 2026-12-13 20:51; `behavior/actions/subset_compare.py --split val`).

The sample was checked before use:
- every id is a val window of manifest v2;
- the labels equal the manifest's, and the class order is P1's;
- `val_predictions.csv` agrees with the argmax of `val_probs.npz` on 400 of 400 windows;
- Qwen3-VL-4B-Instruct ran zero-shot, on 8 frames, with Team 1's blur.

Every model is scored on exactly these windows. Balanced macro-F1 is not comparable to the full-val
table above (other class mix).

| Model (same 400 windows) | Macro-F1 | 95 % CI (clip bootstrap, s0) | Accuracy |
|---|---|---|---|
| Keypoint ST-GCN W32 (3 seeds) | 0.725 ± 0.010 | 0.670–0.768 | 0.724 |
| RGB MViTv2-S, blurred (P2) | 0.860 | 0.814–0.896 | 0.860 |
| Late fusion, w = 0.5 (3 seeds) | 0.874 ± 0.005 | 0.836–0.907 | 0.875 |
| Qwen3-VL-4B zero-shot (P2) | 0.264 | 0.206–0.320 | 0.273 |

- Qwen3-VL reproduces P2's reported 0.2643 / 0.2725 exactly.
- It is far below every trained model. The paired clip-bootstrap differences (W32-s0) are all
  negative:
  - Qwen − keypoint −0.469 (−0.534 to −0.382);
  - Qwen − RGB −0.595 (−0.667 to −0.519);
  - Qwen − fusion −0.616 (−0.680 to −0.542).
- It predicts carry for 179 and transfer for 110 of the 400 windows, so most fine-grained classes
  collapse. Its best per-class F1s are stand_up 0.36, transfer 0.34 and sit_down 0.33.
- Fusion is above RGB on this sample too (0.874 vs 0.860), consistent with the full-val result.

**Per class** (F1, mean of 3 seeds; RGB is one run; `p1_val_confusion_matrices.png`):

| | pick_up | put_down | carry | transfer | enter | exit | sit_down | stand_up |
|---|---|---|---|---|---|---|---|---|
| Keypoint | 0.722 | 0.714 | 0.666 | 0.651 | 0.755 | 0.756 | 0.791 | 0.735 |
| RGB | 0.824 | 0.803 | 0.736 | 0.644 | 0.945 | 0.944 | 0.918 | 0.904 |
| Fusion | 0.848 | 0.830 | 0.754 | 0.701 | 0.946 | 0.943 | 0.925 | 0.913 |

Where each model fails:

- **Keypoint:** confuses pick_up with put_down (15 % each way: the same motion reversed) and enter with
  exit (21 % of enter predicted as exit).
- **RGB:** separates enter from exit almost perfectly (0.95). Scene context such as doors and direction
  is visible to it.
- **Transfer** is the one class where keypoints match RGB (F1 0.651 vs 0.644), and fusion adds most there
  (0.701): two people's poses carry the exchange.

**Person size** (val macro-F1; bins fixed on train before any result):

| Person height | n | Keypoint | RGB | Fusion |
|---|---|---|---|---|
| < 50 px | 611 | 0.239 | 0.603 | 0.608 |
| 50–100 px | 757 | 0.640 | 0.782 | 0.812 |
| 100–200 px | 2,050 | 0.766 | 0.853 | 0.871 |
| ≥ 200 px | 1,702 | 0.782 | 0.861 | 0.874 |

- The privacy gap is a **small-person** effect: 0.36 under 50 px, 0.08 at ≥ 200 px.
- The bins differ in class mix (`p1-thinning-study-v2.md` §person height), so part of the difference is
  composition. It is not adjusted.

**Annotation-dependent shortcut (negative finding).**

- When every grid point of the window is filled with pose, including frames MEVA's activity span does not
  cover, W32 drops from 0.724 to **0.399** (thinning study, `pad_full` probe).
- A rule that only counts posed points reaches 0.276.
- So the model partly uses *when* pose is present inside the labelled span, a property of MEVA's labels,
  not of the motion.
- In deployment, pose is present in every frame, so the val score overstates live accuracy. This is the
  main caveat on the keypoint numbers.
- P2's RGB windows were not probed this way.

## 4a. Data-size ablation (P2's RGB model, val; added 2026-12-13)

How much does MViTv2-S (head-blurred) lose with 35 % of the training data? The controlled comparison is
**35 % vs 100 % of train at the same 4-epoch schedule**. Both runs:
- used blur team1, seed 0, the same lr, weight decay and batch size;
- were evaluated on the same 5,120 val windows.

Script: `evaluation/team2/p2_data_size.py`; config `configs/actions/p2_data_size.yaml`. The 8-epoch
final model is a longer schedule and is shown for reference only, never as the ablation.

**Checks on P2's `35pct-4ep` folder** (delivered 2026-12-13 20:29):
- `val_probs.npz` covers every val window of manifest v2 (`69ff8212…`), labels equal and in P1's class
  order;
- `n_train` 7,811 = ⌊0.35 × 22,319⌋;
- `eval_test` false, so no test was read;
- recomputed val macro-F1 0.8001, equal to the reported value.

| Train data | Epochs | n train | Val macro-F1 (95 % clip CI) | Val acc | Source |
|---|---|---|---|---|---|
| 35 % | 4 | 7,811 | **0.800** (0.773–0.815) | 0.830 | recomputed from `val_probs.npz` |
| 100 % | 4 | 22,319 | **0.837** (—) | 0.867 | P2 reported (`p2-mvit-actions.md` @ d9c4b41); predictions not shared |
| **Δ (35 % − 100 %), controlled** | 4 | | **−0.037** | −0.037 | |
| 100 % (final model, reference only) | 8 | 22,319 | 0.840 (0.816–0.853) | 0.871 | recomputed; longer schedule |

- **Effect:** with 35 % of the data the model keeps 95.6 % of its macro-F1 (−0.037).
- **Learning curves:** the gap shrinks every epoch: −0.187, −0.099, −0.062, −0.037. The 35 % run
  takes 35 % of the optimiser steps per epoch, so at a matched step count the gap would be smaller,
  and it is still closing at epoch 4.
- **Per class** (35 %, 4 epochs): the object classes are lowest, as in the full model:
  - carry 0.676, transfer 0.626, put_down 0.737;
  - body actions stay at 0.87–0.92.
- **Limits:**
  - One seed per arm.
  - The 100 % arm's predictions were not shared, so the −0.037 has **no paired interval**. The 35 %
    run's own clip interval (0.773–0.815) excludes 0.837.
  - The 35 % subset is a seeded random sample of train windows, not stratified by class or clip.

Figure: `p2_data_size_ablation.png` (learning curves; final points with intervals).
Outputs: Drive `results/p2-data-size/`.

## 4b. Held-out test (5,463 windows, 200 clips; scored once, 2026-12-14)

**Run.** Kaggle `final-eval-independent`, driver `20261214-075344`, results
`results/p1-independent/20261214-075550/` (Drive; copy in `outputs/p1-independent/`).
- Code `c4ac74a`, not dirty; 2× T4; 360 s. `PROTOCOL_DEVIATION.json`: `official: false`, decision 0010
  Proposed at run time, protocol sha256 `ee9413ea…` (identical to the committed
  [p1-independent-evaluation.md](p1-independent-evaluation.md)).
- Inputs frozen before the run: the three W32 checkpoints, P2's `test_probs.npz` (`0824769e…`) and the
  fusion weight 0.5 (`a01e56c`). Nothing was selected, tuned or rerun after test was read.
- Checks: the val re-check matches the stored val probabilities exactly (max |Δp| 0.0, 3 seeds); all
  5,463 windows paired by sample id with P2 (0 dropped, 0 abstained, 0 empty skeletons); labels equal
  manifest v2 (`69ff8212…`). P1 recomputed every macro-F1 locally from the saved `test_probs.npz`
  (identical to 4 decimals).
- Consolidated by `evaluation/team2/p1_test_report.py` into `outputs/p1-test-report/`
  (`p1_test_numbers.json`, `p1_test_tables.md`); figures in §12.

**Models, same 5,463 windows.** Keypoint and fusion: mean ± SD over 3 seeds; CIs: clip bootstrap per
seed (200 clips, 2,000 draws).

| Model | Val macro-F1 | Test macro-F1 | Test 95 % CI | Test acc. | Test − val |
|---|---|---|---|---|---|
| Keypoint ST-GCN W32 | 0.724 ± 0.003 | **0.704 ± 0.009** (0.707, 0.711, 0.694) | 0.674–0.735; 0.675–0.740; 0.657–0.725 | 0.717 | −0.019 |
| RGB MViTv2-S (heads blurred, P2) | 0.840 | **0.853** | 0.839–0.864 | 0.873 | +0.013 |
| Late fusion, w = 0.5 | 0.857 ± 0.001 | **0.870 ± 0.004** (0.874, 0.871, 0.865) | 0.859–0.886; 0.856–0.884; 0.850–0.878 | 0.884 | +0.013 |

**Paired differences** (paired clip bootstrap, 95 %; per seed s0; s1; s2):

| Contrast | Val | Test | Test mean |
|---|---|---|---|
| RGB − keypoint | +0.118 (0.102–0.141); +0.113 (0.096–0.139); +0.118 (0.101–0.143) | +0.145 (0.121–0.177); +0.141 (0.115–0.176); +0.159 (0.131–0.193) | **+0.149** |
| fusion − RGB | +0.017 (0.007–0.026); +0.019 (0.011–0.025); +0.016 (0.007–0.026) | +0.021 (0.013–0.028); +0.018 (0.008–0.026); +0.013 (0.003–0.021) | **+0.017** |
| fusion − keypoint | +0.136 (0.120–0.155); +0.132 (0.116–0.154); +0.134 (0.119–0.158) | +0.166 (0.145–0.192); +0.160 (0.137–0.186); +0.172 (0.149–0.199) | **+0.166** |

Every test interval excludes 0, on every seed.

**Per class, test F1** (mean over seeds; val in brackets):

| Class | Keypoint | RGB | Fusion |
|---|---|---|---|
| pick_up | 0.681 (0.722) | 0.820 (0.824) | 0.838 (0.848) |
| put_down | 0.673 (0.714) | 0.791 (0.803) | 0.815 (0.830) |
| carry | 0.632 (0.666) | 0.798 (0.736) | 0.817 (0.754) |
| transfer | 0.567 (0.650) | 0.698 (0.644) | 0.762 (0.701) |
| enter | 0.755 (0.755) | 0.936 (0.945) | 0.933 (0.946) |
| exit | 0.746 (0.756) | 0.934 (0.944) | 0.935 (0.943) |
| sit_down | 0.816 (0.791) | 0.932 (0.918) | 0.935 (0.925) |
| stand_up | 0.763 (0.735) | 0.914 (0.904) | 0.925 (0.912) |

Main confusions are the same on test as on val: pick_up ↔ put_down for all three models, and enter → exit
for the keypoint model (227 of 1,150 enter windows, W32-s0; RGB 60).

**By person height** (bins fixed on train; macro-F1, mean over seeds):

| Height | n | Keypoint | RGB | Fusion | RGB − keypoint |
|---|---|---|---|---|---|
| < 50 px | 899 | 0.327 | 0.757 | **0.732** | +0.430 |
| 50–100 px | 1,339 | 0.708 | 0.855 | 0.869 | +0.148 |
| 100–200 px | 1,369 | 0.706 | 0.834 | 0.855 | +0.127 |
| ≥ 200 px | 1,856 | 0.759 | 0.859 | 0.881 | +0.100 |

**By site** (macro-F1 / accuracy): admin (168 windows, only enter and exit present) keypoint 0.263 / 0.917,
RGB 0.982 / 0.982; bus (682) 0.705 / 0.742, 0.829 / 0.859, fusion 0.852 / 0.877; hospital (569) 0.644 / 0.656,
0.795 / 0.833, 0.829 / 0.857; school (4,044) 0.698 / 0.713, 0.856 / 0.876, 0.871 / 0.885. The low admin
macro-F1 is an artefact of averaging over classes the keypoint model predicts but that are absent there;
its accuracy is 0.917.

**Sensitivity:** without the two deliberate clips (G330, G331; 5,160 windows, 198 clips): keypoint 0.703,
RGB 0.853, fusion 0.871. Without the 101 test clips on the golden candidate list (1,219 windows, 99 clips):
keypoint 0.634, RGB 0.848, fusion 0.871.

**Four models on P2's balanced Qwen test sample** (400 windows, 50 per class; CIs s0):

| Model | Macro-F1 | Accuracy | 95 % CI |
|---|---|---|---|
| Keypoint | 0.744 ± 0.024 | 0.744 | 0.705–0.792 |
| RGB MViTv2-S | 0.849 | 0.848 | 0.811–0.883 |
| Fusion | **0.888 ± 0.004** | 0.888 | 0.860–0.923 |
| Qwen3-VL-4B zero-shot | 0.260 | 0.275 | 0.204–0.315 |

Paired (s0): Qwen − keypoint −0.493 (−0.558 to −0.429); Qwen − RGB −0.589 (−0.652 to −0.524);
Qwen − fusion −0.633 (−0.693 to −0.572). Val on the same design: fusion 0.874, RGB 0.860, keypoint 0.725,
Qwen 0.264.

**Reading.**
- Test reproduces every val ranking and every val conclusion: fusion > RGB > keypoint, with all paired
  intervals excluding 0 on all seeds, and Qwen3-VL far below all three.
- The keypoint model loses 0.019 from val to test, about 2 seed SDs; RGB and fusion gain 0.013. The
  privacy–utility gap is therefore *larger* on test (+0.149 vs +0.116, means over seeds). The keypoint
  drop is consistent with window and epoch selection on val (selection optimism); RGB was not selected
  among variants the same way.
- The fusion gain over RGB holds exactly (+0.017 val and test) and is again largest on transfer
  (+0.064 F1 over RGB), the class behind handoff.
- **Negative:** below 50 px fusion is 0.025 *worse* than RGB alone (0.732 vs 0.757). The fixed weight
  lets the weak skeleton model pull small-person predictions down. A size-dependent weight could fix
  this, but it would have to be chosen on val and checked on new data; it was not done.
- **Negative:** keypoint transfer F1 falls from 0.650 (val) to 0.567 (test), the largest per-class drop.
- **Negative:** on the 99 test clips outside the golden candidate list, the keypoint model drops to
  0.634, while RGB and fusion do not move. These are different clips, not a leak (train and val contain
  no golden clip); it shows the skeleton model varies more across scenes.
- The annotation shortcut of §4 applies to test too (test windows are built like val ones), so test
  keypoint accuracy also overstates deployment accuracy.

## 5. From annotated boxes to Team 1's tracks (9 val clips)

Source: `p1-real-data-validation.md`, Team 1 run `20261212-133f92b`. The tracks pass the contract
validator, and keypoints are present on 100 % of person boxes.

- **Detection:** Team 1 finds 60 % of MEVA's labelled people. Recall by person height is 0.34 under
  50 px, 0.71 at 50–100, 0.83 at 100–200 and 0.92 at ≥ 200 (`team1_person_recall_by_height.png`).
- **Detector-box shift:** on the 64 windows where a Team 1 track follows the labelled actor, W32-s0 drops
  from 0.740 (MEVA boxes) to 0.502 (Team 1 tracks): −0.238, CI 0.070–0.369.
- Over all 110 windows, counting windows no track follows as wrong, the drop is 0.650 → 0.387
  (`detector_box_shift.png`).
- **Attribution:** perception (missed or switched tracks: 46 of 110 windows have no following track)
  and keypoint quality (mean keypoint confidence 0.27–0.30 on the far school cameras) both contribute.
  The two are not separated causally.

## 6. Events

- **Integration:**
  - Team 1 tracks flow through W32 actions, the P3 transformer ownership (0.3 / 0.5 s), and the 7
    indicators of `configs/indicators.yaml`.
  - The run produces contract-valid `ownership.jsonl` and `events.jsonl`, and no component falls back:
    warnings are errors, and the model is loaded by path.
  - Action scores are evidence only and do not change which events fire.
- **Val, MEVA labels (9 clips, 7 events):**
  - The theft in G331 is found on Team 1's tracks by both ownership models. All 6 handoffs are missed.
  - The transformer raises 30 abandoned and 15 unattended alerts on fragmented bag tracks; these are
    unscored, because MEVA has no such labels.
- **Golden (held out, 8 clips, 11 labelled events; `p1-golden-events.md`):**
  - **D5 on MEVA's boxes:** 0 / 11 found; 17 (transformer) and 5 (rules) false positives.
    - 9 of the 11 events cannot be evaluated: MEVA boxes the object for at most 23 % of the labelled
      interval.
    - 21 of the 22 false positives are real interactions with non-bag objects, outside the label scope.
  - **D6 on Team 1's tracks** (Ahmad's delivery, verified frozen; run once at `08ab1cf`):
    - rules: 1 / 11 found (G331's abandoned handbag, start error 0.1 s), 70 false positives;
      micro P 0.014, R 0.091, F1 0.024.
    - transformer: 0 / 11 found, 170 false positives.
    - Objects are boxed in every labelled interval now, so the limit is no longer coverage. It is
      wrong event types at the right moment (4 of the transformer's misses), 14–18-s timing errors,
      static objects in an empty room (G299) and fragmented object tracks in crowds.
    - Details in `p1-golden-events.md` §3.
- **Zone indicators** (left in zone, restricted entry, loitering) cannot be evaluated: there are no zone
  files for MEVA cameras. They are verified only on synthetic scenes (micro F1 0.84, commit `096f171`).
- **Throughput (Team 2 stage only):** 300-s clip, 3,004 frames, laptop CPU, 4 torch threads
  (`p1_throughput.png`).
  - transformer + W32: 15× real time (6.7 ms/frame); rules + W32: 22×; rules alone: 203×.
  - Perception, the dominant cost of the end-to-end system, is Team 1's and not measured here.

## 6a. P2's RGB model per person, and D6 inputs (added 2026-12-13)

**Per-person RGB adapter** (`behavior/actions/rgb_runtime.py`, `configs/actions/rgb_runtime.yaml`, frozen
before any golden or test use):
- P2's MViTv2-S (heads blurred; Drive `runs/p2-rgb-actions-mariam/best.pt`, sha256 `2fb8f5a5…`, epoch 7,
  val macro-F1 0.8398, which her `val_probs.npz` reproduces exactly) is run on any `tracks.jsonl`.
  It is not retrained or tuned.
- It scores the keypoint model's windows (same end times, 32 points at 10 fps, one per second per
  person), so each RGB score pairs with a keypoint score. `behavior.run --rgb-scores` fuses them at the
  frozen weight 0.5.
- The clip is P2's: union of the person's boxes + 20 % per side, resized to 224 (INTER_AREA), every 2nd
  frame, Team 1's head blur on the crop, Kinetics normalisation.
- **Parity on val:** P2's own 22 val windows of G638 (2018-03-15 15:30), MEVA boxes, through the
  adapter, against her saved probabilities.
  - Top class agrees on 22 / 22, and accuracy is the same (20 / 22).
  - Probabilities differ by 0.001 on average and 0.054 at most: her clips went through an mp4 encode,
    the adapter's crops do not.
  - Only one val video was checked locally (MEVA's S3 serves ~3 MB/min here). The Kaggle `golden`
    sequence repeats the check on all 9 Team 1 val videos.
- **Integration on Team 1's G638 val tracks** (run `20261212-133f92b`, 54 people):
  - 727 per-person RGB scores: 32 min on a laptop CPU (~2.7 s per window). Throughput needs a GPU;
    Kaggle `golden` runs it there.
  - `behavior.run --actions-model W32-s0 --rgb-scores` gives the same 11 contract-valid events as the
    keypoint model alone (action scores are evidence, not triggers).
  - The fused score replaces the keypoint score in the evidence of 7 of the 11. Example: for an
    abandoned bag, `put_down` goes from 0.012 (keypoint) to 0.43 (fused).
  - Not scored against labels: no MEVA activity covers these events. Outputs are under
    `outputs/p1-rgb-runtime/` (not in git).

**D6 inputs** (superseded the same evening: Ahmad delivered Team 1's golden tracks, verified as the frozen
run; D6 in §6 and `p1-golden-events.md` §3). The fallback below was: Team 1 had no tracks for the 8 golden
event clips, so P1 would generate them with Team 1's frozen
pipeline (`evaluation/team2/golden_tracks.py`, `configs/golden_tracks.yaml`, Kaggle notebook
`hz-golden-tracks.ipynb`).
- Exactly the val run `20261212-133f92b`:
  - Team 1's code at `133f92b`, in a clean checkout;
  - its `configs/perception.yaml` (sha256 `3f695213…` checked), with only the two weight paths
    replaced;
  - 10 fps, whole clips from MEVA's public S3;
  - the run's two weight files, checked by sha256 (detector `5c7b1b2d…`, re-ID `accab199…`).
- No fallback: perception silently uses COCO or stock weights when no path is given, so the driver
  refuses to start without the exact files.
- Each output must pass the contract validator, cover ≥ 98 % of the clip's frames and have keypoints on
  every person box. `run.json` records the commit, config, weight and video hashes and package versions,
  and says the run was made by Team 2 with Team 1's pipeline.
- The golden event labels are not read.
- **Blocked:** P1 cannot reach the two weight files. They are in Team 1's Drive (Ward's
  `rfdetr-m-pipeline-final-v1-s0`); none of the 12 checkpoints in the shared folders matches.

## 7. Limitations

- **Test is P1's independent evaluation.** It was scored once at `c4ac74a` while decision 0010 was
  Proposed, so it becomes the team's official test result only if 0010 is accepted (the official
  `final-eval` uses the same code, checkpoints and weight). Model and window selection used val only, so
  val numbers are optimistic for the selected configuration; test is not (§4b).
- **RGB comparability:**
  - P2's MViTv2-S is one run. Its `metrics.json` carries no commit hash; its doc ties it to
    `mvit_train.py` blob 7c0947d on `mariam/mvit-actions` (checked: the branch file has that blob), and
    its `history.csv` matches the doc epoch by epoch.
  - It used the same 5,120 windows, labels and class order, all verified by sample id.
  - Its window construction (pixel crops over the clip) differs from ours (pose grid), so the gap mixes
    modality with input design.
  - The blur ablation exists on split v2 (cost 0.026, above). So does the data-size ablation
    (§4a). The v1 result (0.044, 35 % of train) is superseded and not used.
  - Qwen3-VL was run on a balanced 400-window sample (val and test), not on the full split. It is
    compared only on that sample.
  - P2's test probabilities and manifest v2 hold the same 5,463 test windows; fusion matched all of
    them by sample id (0 dropped). (An earlier draft counted 5,464: the test pose cache holds 5,463
    windows plus its manifest file.)
- **The shortcut above:** val and test keypoint accuracy overstate deployment accuracy (test windows
  are built like val ones).
- **Fusion on small people (test):** the fixed 0.5 weight is 0.025 below RGB alone under 50 px
  (0.732 vs 0.757). A size-dependent weight was not tried (it would need val selection first).
- **Privacy:**
  - Keypoints remove access to appearance (face, clothing, colour).
  - They are **not anonymous**: gait and body proportions can identify people.
  - No formal privacy guarantee is claimed.
  - The RGB baseline blurs heads but sees everything else.
- **Events:** 7 val and 11 golden labels, one annotator, two hand-picked clips holding 9 of the 11.
  These are case studies, not population estimates.
- **Ground truth:**
  - MEVA's boxes cover only activity participants, so "ground-truth tracks" event runs (D5) cannot see
    left objects.
  - Whole-clip hand-corrected tracks do not exist.
- **Synthetic vs real:** the seven-indicator check is synthetic; the real-data checks cover 4 indicators.

## 8. Conclusions

1. Keypoint-only recognition reaches 0.72 macro-F1 on MEVA val and **0.70 on the held-out test**
   (3 seeds). That is 0.12 (val) and 0.15 (test) below a head-blurred RGB model, and the gap is
   concentrated in people under 100 px tall (test: +0.43 below 50 px, +0.10 at ≥ 200 px).
2. Late fusion at a fixed 0.5 weight beats RGB alone by 0.017 on val and on test (every seed's interval
   excludes 0), reaching 0.870 on test. Transfer, the most behaviour-relevant class, gains most. Below
   50 px it is slightly worse than RGB alone.
3. Moving from annotated boxes to a real detector and tracker costs about a third of the keypoint
   model's macro-F1 on the windows a track follows (0.740 → 0.502), and 42 % of the labelled windows
   (46 of 110) have no track following the actor at all.
4. The integrated pipeline runs end to end, faster than real time on a CPU, with every trained component
   loaded. On the held-out golden clips with Team 1's tracks, event precision is very low (rules 1 TP,
   70 FP; transformer 0 TP, 170 FP; 11 labels). Detection is not the bottleneck: the objects are boxed.
   The errors are event typing, timing, and alerts on static or fragmented objects.

## 9. Findings for the Airbus presentation

- **Privacy has a price, and we measured it.** Skeleton-only actions are 0.72 macro-F1 vs 0.84 for
  head-blurred RGB on the same 5,120 val windows, and **0.70 vs 0.85 on the 5,463 held-out test
  windows**. Most of the gap is in people smaller than 100 px.
- **Faces are cheap to remove, appearance is not.** Blurring heads costs the RGB model 0.026
  macro-F1 (P2); dropping all pixels for skeletons costs another 0.12.
- **Combining both wins.** A fixed 50/50 fusion reaches 0.857 on val and 0.870 on test (+0.017 over
  RGB on both). It helps most on object transfer, the class that matters for handoffs.
- **Camera placement matters more than model choice.** At ≥ 200 px the skeleton model is within 0.08
  (val) / 0.10 (test) of RGB; at < 50 px it is unusable (0.24 val, 0.33 test, vs 0.76 for RGB).
- **Real tracking is the bottleneck.** Real detections lose 0.24 macro-F1 compared with annotated
  boxes on the windows a track follows, and 40 % of labelled people are not detected (9 val clips).
- **Honest status:**
  - The pipeline runs end to end at 15× real time (behaviour stage, CPU).
  - Held-out event accuracy on Team 1's golden tracks is very low: rules 1 of 11 events found, 70 false
    alarms; the learned transformer 0 of 11, 170 false alarms. RGB fusion does not change this,
    because actions are evidence, not triggers (`p1-golden-events.md` §3).
  - The held-out test confirms every val ranking (P1's independent evaluation; decision 0010 is still
    Proposed).
  - On annotation-only boxes, the engine's false alarms are real exchanges of non-bag objects, a scoping
    question for Airbus (which objects matter).

## 10. Requirement completion

Status: **done** = implemented and evaluated as specified (test results: P1's independent run at
`c4ac74a`, official once decision 0010 is accepted); **done (val)** = evaluated on val only; **partial**;
**blocked** (by whom); **not done**.

| Req. | Requirement | Implementation | Evidence / result | Status | Remaining |
|---|---|---|---|---|---|
| A1 | Pose extraction on MEVA tracks | `pose_extract.py`, `pose_migrate.py` | 27,436 train+val windows; 5,463 test windows; v2 gate passed | done | — |
| A2 | Same pose model as Team 1 | settings from `configs/perception.yaml` | Team 1 run 133f92b: identical model and settings; detector-box shift −0.238 | done | — |
| A3 | Keypoint model from scratch, no pixels | ST-GCN (`stgcn.py`, `train.py`) | W32 0.7235 ± 0.0031 val | done | — |
| A4 | P2's split and classes | split v2, manifest `69ff8212…` | identical ids, labels, class order to P2 (5,120 / 5,120) | done | — |
| A5 | Shared loader | P2's manifest read as is | separate entry points by design | done | — |
| A6 | Test macro-F1, per class | `final_eval.py`; `test_compare.py`; independent mode `independent_eval.py`; `p1_test_report.py` | test 0.704 ± 0.009 (3 seeds), per class, confusion, CIs, size, site, golden overlap (§4b); every number recomputed from `test_probs.npz` | **done** (independent run, once, `c4ac74a`) | official status: decision 0010 |
| A7 | Keypoint vs RGB table | `val_compare.py`, `test_compare.py` | +0.116 val, +0.149 test (means over seeds) | done | — |
| A8 | Three seeds | W32 s0–s2 | seed SD 0.0031 val, 0.0092 test | done | — |
| B1 | Accuracy by person size | bins fixed on train | val and test per bin for 3 models; Team 1 recall by height | done | — |
| C1 | Late fusion | `fusion.py`; weight frozen 0.5 (`a01e56c`); per-person RGB adapter `rgb_runtime.py` | +0.017 over RGB on val (out-of-fold) and on test; adapter parity 22/22 (§6a) | done | — |
| C2 | Four-model table | `val_compare.py`, `test_compare.py` (3 models, full split); `subset_compare.py` (all 4 on P2's balanced Qwen sample) | test, 400 windows: fusion 0.888, RGB 0.849, keypoint 0.744, Qwen3-VL 0.260 (val: 0.874, 0.860, 0.725, 0.264) | done | — |
| C3 | Privacy headline | paired bootstrap + P2's blur ablation | +0.118 (0.102–0.141) val, +0.145 (0.121–0.177) test (s0), by size; blur costs 0.026 more (P2, val) | done | — |
| — | Blur / data-size ablation | P2's runs; `p2_data_size.py` (P1 check) | blur: 0.863 → 0.837 (4 ep, reported); data size: 35 % → 0.800 vs 0.837 at 4 ep, Δ −0.037 (§4a) | done (val; P2's runs, one seed each) | — |
| D1 | 7 indicators | `behavior/events/` | 4 fire on real data; all 7 on synthetic (micro F1 0.84) | done (synthetic) / partial (real) | zone files for real cameras |
| D2 | Thresholds and zones in config | `configs/indicators.yaml`, `configs/zones/` | no thresholds in code | done | — |
| D3 | Tracks + actions + ownership → events | `behavior/run.py` (`--rgb-scores`) | contract-valid on 9 val + 8 golden clips; RGB fusion at 0.5 on Team 1 val tracks (§6a) | done | — |
| D4 | Evidence on every event | `Event.evidence` | W32 scores on 7/7 and 49/49 val events | done | — |
| D5 | Rules / models on ground-truth tracks | `golden_eval.py` (`b4f53fe`) | 0/11 on MEVA boxes; 9/11 cannot be evaluated; golden B GT checked and unusable (10-s windows, no labelled event inside) | **partial**: structurally limited | whole-clip GT tracks (none exist) |
| D6 | Event F1 on Team 1's tracks | Ahmad's golden tracks (verified: commit, config, both weight hashes, 8 / 8 clips, coverage) → `golden_eval.py` at `08ab1cf` → `golden_d6_analysis.py`; RGB-fused rerun at `6124df8` with Kaggle `golden`'s RGB scores (parity 22/22 on val) | rules micro F1 0.024 (1 TP, 70 FP, 10 FN); transformer 0.000 (0 TP, 170 FP); RGB-fused: identical events and P/R/F1, only evidence values change (`p1-golden-events.md` §3.4) | **done** (golden, held out, keypoint-only and RGB-fused, each run once) | — |
| — | Throughput | `p1-throughput` | 15× real time (Team 2 stage) | done (stage only) | end-to-end is Team 1's |
| X1 | No tuning on test/golden | guards in `final_eval.py`, `meva_events.py`, `golden_eval.py` | `eval_test: false`; golden run once, committed first | done | — |
| X2 | Design doc + review | `p1-design-keypoint-action-model.md` | teammate comment not recorded | partial | P3 comment |
| X3 | W&B logging | offline runs on Drive | 13 offline training runs, the same 13 on Drive `wandb/` and in `outputs/wandb-offline/`; this machine has no W&B login | partial | P1: `wandb login`, then `wandb sync` (§11) |
| X7 | "Why" note | `behavior/actions/README.md` | — | done | — |
| X8 | Privacy in outputs | crops never saved; no images in git | CI + decision 0003 | done | — |

**Missing from P1's original responsibilities:**

1. Official status of the test scores. They come from P1's independent evaluation (decision 0010
   Proposed); acceptance of 0010 by P3, Nour and Team 1 would make them official without a rerun of
   different code.
2. Valid whole-clip ground-truth tracks for D5.
3. W&B sync of the offline runs (needs P1's login).

Everything else is complete on val or synthetic data, with the limits above.

## 11. Reproduce

Code at `hanan/p1-integration` (this commit). Data, weights and run folders are on Drive, never in git.
Stage-by-stage guide from raw video, with the verification record: [p1-pipeline-execution-guide.md](p1-pipeline-execution-guide.md).

```bash
uv sync --extra behavior
# val comparison and frozen fusion weight
uv run --extra behavior python -m behavior.actions.val_compare --manifest meva_windows_v2.jsonl \
    --study <study copy with W32-s{0,1,2}/val_probs.npz> --p2 mvitv2_s=<P2 folder> --out OUT --figures
# Team 1 val tracks: events and detector-box shift
uv run --extra behavior python -W error::UserWarning -m evaluation.team2.meva_events --ann-dir ANN \
    --pred-tracks <team1>/val --actions-model <W32-s0/best.pt> --out OUT
uv run --extra behavior python -m evaluation.team2.track_shift --help
# golden: audit, then the one held-out run
uv run --extra behavior python -m evaluation.team2.golden_audit --labels L.csv --events L.jsonl \
    --clips L.jsonl.clips.txt --ann-dir ANN --out OUT
uv run --extra behavior python -W error::UserWarning -m evaluation.team2.golden_eval --truth L.jsonl \
    --clips L.jsonl.clips.txt --ann-dir ANN --out OUT [--pred-tracks TEAM1 --actions-model W32]
# every number and figure of this document
uv run --extra behavior python -m evaluation.team2.p1_final_figures --study STUDY --p2 P2 \
    --val-compare val_compare.json --golden GOLDEN_OUT --audit golden_audit.json \
    --throughput throughput.json --out OUT
# demo: the behaviour stage on one Team 1 tracks file
uv run --extra behavior python -W error::UserWarning -m behavior.run <clip>/tracks.jsonl \
    --out-dir OUT --actions-model <W32-s0/best.pt>  # ownership: configs/ownership/pipeline.yaml
```

**Test, independent P1 evaluation (decision 0010 Proposed):** Kaggle driver
`notebooks/team2/hz-p1-kaggle.ipynb`. The driver clones `BRANCH` from GitHub, so push the branch first.

1. Check that `BRANCH = "hanan/p1-integration"` (it holds the frozen weight `a01e56c` and the
   independent mode).
2. Run `SEQUENCE` = `test-poses-independent` (CPU, ~1 h).
3. Then run `final-eval-independent` (GPU, minutes). It:
   - re-checks the three seeds on val and scores them on test once;
   - scores P2's `test_probs.npz` alone and fused at 0.5 on the matched windows;
   - runs `test_compare` (shared and full set, per class, confusion, clip CIs, person size, golden
     overlap, two figures);
   - compares all four models on P2's balanced Qwen test sample.
4. Results land in `results/p1-independent/<timestamp>/`, marked by `PROTOCOL_DEVIATION.json`.
   Protocol: [p1-independent-evaluation.md](p1-independent-evaluation.md).
5. Done once, 2026-12-14: run `20261214-075550` at `c4ac74a`. Consolidation (reads the run only):

```bash
uv run --extra behavior python -m evaluation.team2.p1_test_report \
    --run outputs/p1-independent/20261214-075550 --val-compare outputs/p1-val-compare/val_compare.json \
    --val-numbers outputs/p1-final/p1_final_numbers.json --out outputs/p1-test-report \
    --figures docs/results/figures
```

Both runs need Kaggle Secrets `RCLONE_DRIVE_TOKEN` and `DRIVE_DATA_FOLDER_ID`. After an acceptance
of 0010 the same notebooks run as `test-poses` / `final-eval` into `results/p1-final`.

**D6** (done once, 2026-12-13). Ahmad's delivery was copied to Drive `tracks/team1-golden/` and verified
(`golden_tracks.verify_delivered`). It was then scored locally at `08ab1cf`:

```bash
uv run --extra behavior python -W error::UserWarning -m evaluation.team2.golden_eval --truth L.jsonl \
    --clips L.jsonl.clips.txt --ann-dir ANN --out outputs/p1-golden-events-d6 \
    --pred-tracks <Drive>/tracks/team1-golden --actions-model <W32-s0/best.pt>
uv run --extra behavior python -m evaluation.team2.golden_d6_analysis --d6 outputs/p1-golden-events-d6 \
    --d5 outputs/p1-golden-events --truth L.jsonl --tracks <Drive>/tracks/team1-golden \
    --out outputs/p1-golden-events-d6/analysis.json --figure docs/results/figures/p1_golden_d6.png
```

**W&B** (once, by P1, after `wandb login`), PowerShell:
`Get-ChildItem outputs\wandb-offline -Directory | ForEach-Object { .venv\Scripts\wandb sync -p faceblind-va $_.FullName }`

**RGB evidence** (GPU). In `hz-p1-kaggle.ipynb` set `SEQUENCE = "golden"`, then GPU T4 x1, Internet on,
the same two Secrets, and Save & Run All (about 1–1.5 h).
- The notebook re-verifies the delivered tracks and checks adapter parity on one val video.
- It then writes `results/p1-rgb-runtime/golden/<clip>/rgb_scores.jsonl` to Drive.
- Then run once locally with `--rgb-dir <Drive>/results/p1-rgb-runtime/golden --out
  outputs/p1-golden-events-d6-rgb` (`p1-golden-events.md` §3.4).

## 12. Figures

| File | Shows | Data |
|---|---|---|
| `p1_fig1_configurations.png` | window / crop study | val |
| `p1_fig3_person_height.png` | keypoint by person height | val |
| `val_models_macro_f1.png` | keypoint vs RGB vs fusion, per seed, CIs | val |
| `val_models_per_class.png`, `p1_val_confusion_matrices.png` | per class, confusions | val |
| `val_models_by_height.png` | 3 models by person height | val |
| `p1_fusion_weight_sensitivity.png` | fusion weight curve, frozen 0.5 | val |
| `detector_box_shift.png`, `team1_person_recall_by_height.png` | Team 1 tracks vs MEVA boxes | val, 9 clips |
| `p1_golden_d5.png` | golden D5, evaluability | golden (held out) |
| `p1_golden_d6.png` | golden D6 on Team 1 tracks, D5 → D6 false positives | golden (held out) |
| `p1_throughput.png` | behaviour-stage speed | G331 val clip |
| `p2_data_size_ablation.png` | 35 % vs 100 % train (4 epochs), learning curves and intervals | val (P2's runs) |
| `p1_test_confusion.png`, `p1_test_models.png` | test confusions (3 models, W32-s0) and test macro-F1 | test (Kaggle run) |
| `p1_test_vs_val_models.png` | val vs test per model, per seed, clip CIs | val, test |
| `p1_test_paired_differences.png` | paired differences, val vs test, per seed | val, test |
| `p1_test_by_height.png` | 3 models by person height | test |
| `p1_system_architecture.png` | the integrated pipeline | — |

The figures were generated by `evaluation/team2/p1_final_figures.py`, `p1_test_report.py`,
`test_compare.py`, `val_compare.py`,
`track_shift.py` and `study_report.py`, together with their numbers (`p1_final_numbers.json`). This
repository keeps PNGs out of git (CI and decision 0003): copies are in `docs/results/figures/` on disk and
on Drive `results/p1-figures/`. The team2 repository commits the charts its own code draws (its decision
0012).

## 13. Use of generative AI (draft for the report; P1 to confirm)

P1's code, analysis scripts and documentation were written with Claude Code (Anthropic) as a coding
assistant under the student's direction. The student set the research questions, the protocol and every
decision on data, splits and held-out use, and reviewed the changes. All experiments were run on the
project's data, and every reported number was recomputed from saved predictions or run outputs, not
generated by the assistant. Commits are authored by the student.

## 14. Inputs inventory (Drive and repository, checked 2026-12-13 15:30; updated 21:00)

Drive searched by modification date (everything changed by others since 2026-12-12), by name
(`test_probs`, `qwen`, `golden`, `ablation`, `blur`, `per_person`, `rgb_scores`, `mvit`) and by listing
the shared folders recursively. Repository: `git fetch --all`, every branch updated since 2026-12-12.

| Artifact | Where | Modified | Contents | Status |
|---|---|---|---|---|
| Golden event labels | shared `team2_golden_events/` (P2) | 12-13 13:21 | CSV, jsonl, clips list; hashes unchanged since the audit | available, verified; no newer version |
| Team 1 tracks | `faceblind-va/data/tracks/team1/20261212-133f92b/val/` (Ahmad) | 12-12 23:10 | 9 clips, all 2018-03-05 / 03-15 val recordings; same camera ids as golden clips (G299, G331, G508, G638) but other dates | available, verified, **val only**; no golden clip anywhere under `tracks/` |
| Golden B corrected GT | Nour's `golden_B/ground_truth/` | 12-06 | MOT gt for 6 × 10-s windows (person, bag) | available, **incompatible** with D5 (no labelled event inside a window) |
| SAM3 pseudo-labels | shared `sam3_pseudo_v4/` (Team 1) | 12-05 – 12-08 | 585 tars, incl. the 8 golden clips: 15 frames every 20 s + one pseudo-label JSON | available, **incompatible** (frames, no tracks) |
| RGB val probabilities | shared `p2-rgb-actions-mariam/` | 12-13 11:14 | `val_probs.npz` (5,120), `metrics.json`, `history.csv`, `best.pt` | available, verified (0.8398 recomputed) |
| RGB test probabilities | shared `p2-rgb-actions-mariam/` | 12-13 18:26 | `test_probs.npz` (sha256 `0824769e…`), `test_metrics.json` (`8564d5bb…`) | available, **verified without reading any score**: 5,463 unique ids = every test window of manifest v2 (`69ff8212…`), none in train/val, labels equal the manifest's, P1's class order, rows finite and summing to 1; same checkpoint as val (`best.pt` md5 unchanged, epoch 7, val 0.8398). Scored by P2 at 18:26, after her approval of 0010 (18:02) but **before 0010 was Accepted**; no commit hash recorded. Copied (not moved) to `faceblind-va-p1/data/runs/p2-rgb-actions-mariam/` for `final-eval`; md5 identical |
| RGB per-person temporal scores | `behavior/actions/rgb_runtime.py` (P1, 12-13) | 12-13 | adapter around P2's frozen checkpoint (§6a) | **done (val)**: parity 22/22 on val |
| Qwen3-VL | shared `p2-rgb-actions-mariam/qwen3vl-v2-bal50/` | 12-13 20:51 | Qwen3-VL-4B zero-shot, 8 frames, Team 1 blur; 400 val + 400 test windows (50 per class): probs, predictions CSV, metrics | available, **verified**: ids in the right split of manifest v2, labels equal, P1 class order, CSV = argmax 800/800; val 0.2643 reproduced. Copied to `faceblind-va-p1/data/runs/p2-rgb-actions-mariam/qwen3vl-v2-bal50/` |
| Blur ablation v2 | `p2-mvit-actions.md` @ d9c4b41 | 12-13 13:45 | 0.863 (no blur) vs 0.837 (blur), 4 epochs, one seed | available, reported; unblurred outputs not shared, so not recomputed |
| Data-size ablation v2 | shared `p2-rgb-actions-mariam/35pct-4ep/` | 12-13 20:29 | `val_probs.npz`, `metrics.json`, `history.csv` (35 %, 4 epochs, blur, seed 0) | available, **verified** (§4a); 0.8001 recomputed. Copied to `faceblind-va-p1/data/runs/p2-rgb-actions-mariam/35pct-4ep/`. The 100 %, 4-epoch arm's predictions were not shared |
| P2 training provenance | `mariam/mvit-actions` | 12-13 | `mvit_train.py` blob 7c0947d, history matches doc | available; no commit hash in `metrics.json` |
| P3 ownership model | `faceblind-va/runs/ownership/ownership_models/transformer-s0/` | 12-12 10:05 | unchanged | available, verified (sha256 `cc3e8fd1…`) |
| Decision 0010 | `docs/decisions/0010-…`; P2's approval commit 8ad336b merged locally (8d7ef02) | 12-13 | Proposed; P1 and P2 approved | **pending** (P3, Nour, Team 1); 0011 Proposed (needs P2 and Nour). Test runs in P1's documented independent mode |
| Other branches | `rozan/small-head-blur` (Team 1 blur docs), `mariam/team2-golden-events` (3f98747, unchanged) | 12-13 | no effect on P1 inputs | — |

Nothing needed is inaccessible: every folder above listed without permission errors.
