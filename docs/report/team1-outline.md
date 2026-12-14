# Team 1 final report: outline and evidence map

Evidence map for Team 1's report and poster (Video AI & System Integration). Each section says what
it argues, which result file backs it, and whether the evidence is ready. Numbers are copied from the
result files; when a result file changes, the report follows it, not this page.

**The report itself:** [`reports/final-team1/main.tex`](../../reports/final-team1/main.tex), in the
course template. Its sections follow the course rubric (Abstract, Introduction, Related Work,
Methodology, Experiments, Analysis and Discussion, Conclusion, two appendices), not the numbering
below. Open items are red `\todo` marks; who fills what is in
[its README](../../reports/final-team1/README.md).

**Headline (scope §3):** label-efficient, face-blind perception: how few labels and how little identity
information good tracks need.

Status: ✅ ready to write · ⚠️ partly there · ❌ missing

## 1. Introduction ✅

- The Airbus brief: find unattended / abandoned objects, handoffs, takings and zone events in recorded
  CCTV, without recognising anyone.
- The privacy line: no facial recognition; heads blurred before any downstream model sees a frame;
  track IDs never linked across videos.
- Team 1's research question (scope §3) and what Team 1 hands to Team 2 (`tracks.jsonl`).
- Source: [project-scope.md](../project-scope.md), [team-split-plan.md](../team-split-plan.md).

## 2. Data ✅

- MEVA (CC BY 4.0) for detection and tracking; MEVID (CC BY 4.0) for re-ID. No staged footage.
- Split by video: 324 / 149 / 111 videos (train / val / test) for the detector.
- Hand-labeled test sets, never used for training (decision 0008): golden A (100 frames, 750 people,
  4 classes) for detection and head blur; golden B (6 windows of 10 s, 25 people, 18 bags) for
  tracking.
- Source: [0008](../decisions/0008-golden-test-set-sampling.md),
  [perception/active_learning/README.md](../../perception/active_learning/README.md) (golden sets table),
  [p1-final-detector-results.md](../results/p1-final-detector-results.md).

## 3. System overview ✅

- Pipeline figure: detect → pose → blur heads → track + re-ID → `tracks.jsonl` → Team 2 → events;
  API + dashboard on AWS.
- Source: [AGENTS.md](../../AGENTS.md) §2, [serving/deploy/README.md](../../serving/deploy/README.md).

## 4. Component 1: label-efficient detection ⚠️

Three training regimes on the same test set (golden A):

| Regime | Status | Source |
|---|---|---|
| 1. COCO RF-DETR-M, no training | ✅ mean AP 0.437 | [p1-final-detector-results.md](../results/p1-final-detector-results.md) |
| 2. Trained on SAM 3 pseudo-labels, no human labels | ✅ 0.521 (+0.085, 95% CI +0.034 to +0.131) | same |
| 3. Human-corrected frames picked by active learning (random / least-confident / disagreement, 3 rounds, 3 seeds) | ❌ code merged (#55), results on Drive `runs/al-v1/analysis/`, **no numbers in the repo** | [perception/active_learning/README.md](../../perception/active_learning/README.md) |

- Also: per-class AP50 (person 0.83 → 0.92, backpack 0.48 → 0.68); the class-index bug that wrongly
  made the early fine-tunes look worse (a lesson worth keeping).
- **Needed:** Nour's results page (mAP vs number of corrected frames and vs labeling minutes, the
  three primary comparisons against random).

## 5. Component 2: face-free re-ID ✅

- Three models, heads blurred: frozen DINOv2 2.7 mAP, OSNet 16.7, fine-tuned DINOv2 **20.6**.
- Blur cost (OSNet): 24.1 → 16.7 mAP. Changed outfit at the floor for all, which is fine because IDs
  are per video.
- Source: [p4-reid-comparison.md](../results/p4-reid-comparison.md),
  [p3-reid-head-blur.md](../results/p3-reid-head-blur.md).

## 6. Tracking with re-ID ✅

- On Golden B, the merged tracker (`8b5baad`) reached 91.58 IDF1 and 80.41 HOTA for people,
  and 74.31 IDF1 and 67.60 HOTA for bags. Restoring confirmed bag sightings recovered
  21 additional matches and added five false positives. ID switch counts were unchanged.
- Report the two simulated outages separately. Person switches fell from 18 to 16 and bag
  switches from 26 to 10. All avoided bag switches came from one scene. Real exits remain
  an open question.
- Dec 14 tracker changes to describe: duplicate-body filter (a weaker person ID whose keypoints
  match a stronger one on every sighting is dropped), returning-person joins (both halves of each
  piece must agree), bag continuity (restore up to 4 sightings lost to the 5-sighting wait; join
  stationary bag pieces across gaps of up to 15 s).
- Same-body merge (`a5c1da4`): two person IDs on one body that hand over become one. Fixed a
  seated man's bag shown abandoned beside him on G331; golden B unchanged (no pair qualifies).
- Use G331 and G506 as qualitative examples. Keep ownership and event accuracy in section 9.
- [December 14 results, earlier ablations and limitations](../results/p4-tracker.md).

## 7. Privacy measured: head blur ✅

- Missed heads on golden A, all 750 people: 28.9% (COCO) → 7.5% (fine-tuned detector + small-person
  blur). Main lever: detection recall.
- Small-person blur and these numbers merged in PR #56
  ([p3-reid-head-blur.md](../results/p3-reid-head-blur.md)).

## 8. System and deployment ⚠️

- One API call: upload clip → annotated head-blurred video, `tracks.jsonl`, ownership, events.
- AWS architecture and cost (about $10–15 a month at our usage).
- Laptop throughput measured Dec 14 (Apple M5, all trained models, `084d6b0`): 3.6-3.8 frames/s on
  bus-stop clips, 0.8 frames/s on the crowded school clip G330 (pose runs per person).
- **Needed:** AWS GPU throughput and cost per video-minute (scope §2, `serving/AGENTS.md`). The
  progress check-in quoted 4.8 frames/s and $0.04/video-minute, but no result file backs it.
- **Needed:** confirmation that the server runs the fine-tuned detector and re-ID weights (S3
  `models/`).

## 9. End-to-end results (joint with Team 2) ⚠️

- Team 2's event scoring on Team 1's tracks (D6 in [p1-traceability.md](../results/p1-traceability.md)):
  9 val clips done; the held-out golden run waits on Team 1 sharing the two frozen weight files with
  Team 2.
- One demo clip walked through: the G331 abandoned bag, before and after stitching.

## 10. Responsible use and limits ✅

- What the system never does (faces, demographics, cross-video identity) and how it is enforced (CI
  rules, contracts, blur before any model).
- Remaining privacy risk: heads of people the detector misses are not blurred (7.5% of heads on
  golden A).
- Limits: all footage from MEVA's three sites (in-domain); one seed for the re-ID models; short golden B
  windows; bag settings chosen with golden B in view; Airbus cameras untested.

## 11. Conclusion and future work ✅

- Answer to the research question in three lines: no human labels needed to beat COCO (+8.5 AP);
  face-free re-ID works for same-outfit reconnection (DINOv2 20.6 mAP blurred); detection recall
  drives both bag tracking and privacy.
- Future: more seeds, hand-drawn head boxes, labeled long clips for re-ID scoring, Airbus footage.

## Who fills what (suggestion, to agree with the team)

| Section | Evidence owner |
|---|---|
| 4 (detection regimes 1–2) | Ward (P1) |
| 4 (active learning) | Nour (P2) |
| 5, 7 | Rozan (P3), Ahmad (P4) |
| 6, 8, 9 | Ahmad (P4) |
