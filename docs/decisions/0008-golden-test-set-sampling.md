# 0008 — Golden test set: a seeded, stratified sample of the held-out clips

- **Status:** Proposed
- **Date:** 2026-12-05
- **Deciders:** @nour-sakr (proposes), Team 1, Team 2
- **Affects:** joint

## Context
The golden test set is the human-labeled data every Team 1 detector and tracker is scored on, and the
base for Team 2's golden events. It must come from `data/splits/detector_test.txt` (111 clips, 3 sites:
school 65, bus 30, hospital 16; 22 cameras), which no model trains on.

The first version was 7 clips **picked by hand**: ranked by MEVA's annotations (most interactions, bags,
crowds), then chosen by watching. Two problems:

- **Selection bias.** Clips chosen for being busy, close and bag-rich are easier or harder than the
  footage the system will meet, so scores on them don't estimate performance on the test split, let
  alone on new footage (Torralba & Efros 2011). The hospital site was left out completely.
- **Correlated frames.** Labeling many frames from 7 clips gives few independent samples: frames of one
  clip share the scene, camera, lighting and people. With m frames per clip and correlation ρ between
  them, n frames are worth only n / (1 + (m − 1)ρ) independent ones (Kish 1965, design effect).

## Decision
Draw the golden set at random, stratified by site, from a seed in `configs/labeling/golden_sample.yaml`
(`seed: 2026`), with `perception/labeling/golden_sample.py`. Each part has its own random generator, so
changing one part never changes another. Same seed + same clip list + same MEVA annotations = same set.

| Part | What | How it is drawn | Labeled in it | Scores |
|---|---|---|---|---|
| (A) Detection | 100 frames, one per clip | Sites in proportion to their clip counts (school 59, bus 27, hospital 14). Within a site: clips in a random order, each at a random time on the 20 s grid that SAM 3 already uses (`sam3_pseudo_v1.yaml`, frames 0, 600, …, 8400) | Boxes for person, backpack, handbag, suitcase, corrected from SAM 3 pre-labels | Detection mAP (`evaluation/team1/detection_map.py`) |
| (B) Tracking | 6 windows of 10 s at 5 fps (50 frames each) | Sites in proportion (school 3, bus 2, hospital 1); one random clip per draw, one random start; a window counts only if MEVA boxes at least one person in it, otherwise another clip of the same site is drawn | Boxes + identities kept across the 50 frames | IDF1 / HOTA |
| (C) Events | 2 clips chosen by hand: school G330 (bag and coat abandoned, ~03:55), bus G331 (suitcase left, owner returns, ~02:57) | **Not random**: found by watching; MEVA annotates neither event | Event labels (Team 2) | Reported **apart** from (A) and (B) |

- **One frame per clip** in (A): 100 frames from 100 different clips (20 cameras) instead of 100 frames
  from a few clips, which gives the most independent samples for the same labeling effort (Kish 1965).
- **Stratification** by site with proportional allocation keeps every site represented and lowers the
  variance of the estimate compared with a simple random draw (Kumar & Raj 2016; Fogliato et al. 2024).
  Allocation uses Webster / Sainte-Laguë, which never takes an item from a site when the total grows.
- **Labeling order.** (A) is written in the order it is drawn (`label_order` 1–100). Any first N rows
  are exactly the sample that `frames: N` would give: still random and still proportional by site. If
  labeling stops early, the labeled part is a valid smaller sample, not a biased one. Raising `frames`
  (e.g. for more bag instances) only appends rows; the first 100 stay in place.
- **Deliberate items stay separate.** (C) exists because the events we need are too rare to appear in a
  random draw. Mixing chosen items into a random sample biases the estimate unless it is reweighted
  (Kossen et al. 2021), so (C) is listed in its own file and scored on its own.
- **Tracking windows** are short continuous stretches with identities, the unit tracking benchmarks
  score on (Milan et al. 2016), kept small so they can be labeled by hand.
- **Proposal for Team 2:** use the 6 tracking clips (B) plus the 2 event clips (C) for the golden event
  set and for the end-to-end run, so both teams are scored on the same footage. Events last longer than
  10 s, so Team 2 would label the whole clips, not only the windows. **Needs Team 2's agreement.**
- **Guard.** All three parts come from `detector_test.txt`, which `sam3_labels.py` already refuses to
  train on. `golden_clips.txt` (union of A, B, C: 101 clips) is also read by the guard, and a test checks
  that it never lists a clip outside `detector_test.txt`.

## Consequences
- Easier: scores estimate performance on the whole test split, per site; anyone can regenerate the set;
  labeling can stop at any prefix; more frames can be added later without relabeling.
- Harder: 100 single frames from 100 clips take more setup in CVAT than 100 frames from a few videos, and
  some frames will be quiet or empty (that is part of the sample: real footage has empty moments).
- The 7 hand-picked clips are no longer the golden set; 2 of them stay as (C). `golden_candidates.py`
  remains as the tool that found them.
- **Limitations:**
  - **In-domain test.** All splits share MEVA's venue, cameras and actors, so scores reflect
    performance at this facility, not on new footage. The split keeps the same moment out of two
    splits, but 4 of the 6 test hours border a training hour on the same date, which may make scores
    somewhat optimistic. We evaluated alternatives (see Consequences) and kept this split.
  - **MEVA only boxes people who are in an activity** (Corona et al. 2021). The (B) filter "has an
    annotated person" is a weak check, and MEVA's boxes cannot serve as ground truth for (A) or (B):
    every person must be labeled by hand.
  - 100 frames give wide confidence intervals for rare classes (suitcase, handbag); report them with
    intervals, and extend (A) if needed.
- Changing the seed or the numbers after labeling starts invalidates the labels: freeze the config once
  CVAT work begins (a later change needs a new decision record).
- **Alternatives to the split, simulated.** We reran Team 2's `make_split.py` (same seed 2026, 200 tries,
  70/15/15 window target; unchanged it reproduces the current split exactly) with other groupings, and
  checked them against: test 15–25 % of clips, all 3 sites in test, transfer ≥ ~100 windows in valid and
  test. MEVA has only 7 recording dates, and they are very uneven (2018-03-11 holds 41 % of the windows).
  Reproduce the table with `data/scripts/simulate_split_alternatives.py` (settings in
  `configs/splits/split_alternatives.yaml`).

  | Option | Clips train / valid / test | Test share of clips | Train windows left | Valid clips |
  |---|---|---|---|---|
  | Current: date + start hour | 324 / 149 / 111 | 19.0 % | 14,401 | 149 |
  | By date, her algorithm | 297 / 56 / 231 | 39.6 % | 15,497 | 56 |
  | By date, criteria enforced (test = 03-07) | 389 / 56 / 139 | 23.8 % | 14,386 | 56 |
  | Half-day blocks, ≥ 2 h gap | 333 / 56 / 195 | 33.4 % | 15,002 | 56 |
  | Current + ±1 h buffer removed from train/valid | 162 / 149 / 111 | 26.3 % | 8,408 | 149 |

  - *By date, her algorithm:* rejected, test is 40 % of the clips (her objective balances windows only).
  - *By date, criteria enforced:* rejected, the test set is a single day and valid shrinks to 56 clips.
  - *Half-day blocks:* rejected, same as by date (only 2018-03-07 has a ≥ 2 h midday gap to split on).
  - *±1 h buffer:* rejected, it removes 42 % of the training windows.

  **Decision:** keep the date + start-hour split for this proof of concept. The golden set config is
  frozen from now on.

## Outcome
- **A (detection):** 100 frames, labeled and frozen on 2026-12-05
  ([golden detection guide](../labeling/golden_detection_guide.md)).
- **B (tracking):** 6 windows (3 school, 2 bus, 1 hospital), 300 frames, labeled in 83 min. Window 3
  (hospital) took 46 min, 55 % of the time. 1 ignore region (window 3: a distant pair that can't be
  separated). Ground truth in MOTChallenge format for TrackEval, one set for people and one for bags
  ([golden tracking guide](../labeling/golden_tracking_guide.md), [data/README.md](../../data/README.md)).
- **Re-entry rule confirmed** by Ahmad (P4): an object that leaves and re-enters within a window
  keeps its ID, a [Project] departure from MOT16 §2.3 so that re-identification isn't penalized.

## References
- Corona, K., et al. (2021). MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity
  Detection. *WACV*.
- Fogliato, R., et al. (2024). A Framework for Efficient Model Evaluation through Stratification,
  Sampling, and Estimation. arXiv:2406.07320.
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based
  science. *Patterns*.
- Kish, L. (1965). *Survey Sampling*. Wiley.
- Kossen, J., et al. (2021). Active Testing: Sample-Efficient Model Evaluation. *ICML*.
- Kumar, A., & Raj, B. (2016). Classifier Risk Estimation under Limited Labeling Resources.
  arXiv:1607.02665.
- Milan, A., et al. (2016). MOT16: A Benchmark for Multi-Object Tracking. arXiv:1603.00831.
- Torralba, A., & Efros, A. A. (2011). Unbiased Look at Dataset Bias. *CVPR*.
