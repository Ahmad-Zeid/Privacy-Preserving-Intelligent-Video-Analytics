# 0007 — Team 1 work split: two workstreams, four roles

- **Status:** Accepted
- **Date:** 2026-11-25
- **Deciders:** Team 1
- **Affects:** team-1

> **Early stage.** This is the starting split, agreed before any training has run. Roles, scope,
> interfaces and dates are expected to shift as we learn what works; when something changes for good,
> write a new record that supersedes this one.

## Context
Team 1 has four people and three weeks (Nov 25 → Dec 16). A split by component (detection, re-ID,
tracking, serving) left one person with almost no deep learning work. We wanted a split that is fair
(everyone trains and compares models), has few cross-person dependencies, and lets everyone explain the
whole pipeline.

Team 1's job has four components:

| | Component | Folders | Main metric |
|---|---|---|---|
| A | Detection & labeling | `perception/labeling/`, `perception/detector/` | mAP vs. human-labeled frames |
| B | Re-ID | `perception/reid/` | mAP / rank-1 on MEVID |
| C | Tracking & integration (incl. head blur) | `perception/tracking/`, `perception/privacy/`, `evaluation/team1/` | IDF1 / HOTA; missed-head rate |
| D | Serving | `serving/` | frames/s, cost per video-minute |

## Decision
Components A and B are each split between two people by aspect; C and D are split into four small
systems pieces, one per person.

| Role | Workstream | Models trained | Systems piece | Owner |
|---|---|---|---|---|
| P1 | Detection | RF-DETR on raw SAM 3 pseudo-labels (no human labels); thresholds, filtering, N vs. S/M | Serving: API, AWS, dashboard | TBD |
| P2 | Detection | RF-DETR on human-corrected frames; random / least-confident / teacher–student disagreement, 3 rounds | CVAT, golden test set, labeling-time measurement | TBD |
| P3 | Identity | OSNet on MEVID; heads-blurred vs. not | Head blur + missed-head rate | TBD |
| P4 | Identity | Frozen DINOv2 → fine-tuned DINOv2 ViT; best embedding in the tracker | Tracker, pipeline, `tracks.jsonl` | `@Ahmad-Zeid` |

Shared results: the detection pair produces one mAP vs. human-labeled-frames curve; the identity pair
produces one CNN vs. transformer table plus IDF1 / HOTA with and without appearance features.

Three interfaces are frozen inside Team 1. Changing one needs a PR note and a review from the other
workstream:

| Interface | Input → output | Baseline that works today |
|---|---|---|
| Detector | frame → `sv.Detections` | COCO RF-DETR (skeleton) |
| Re-ID | list of blurred crops → `(N, D)` embeddings | frozen DINOv2 |
| Pipeline | video path + config → `tracks.jsonl` | `perception/run.py` |

How we work:
- One owner per area; anyone can help anywhere.
- A frozen golden test set (held-out MEVA frames, labeled by all four) and one scoring command come
  before any modeling. Nobody trains on it.
- A one-page design doc (in the PR or `docs/`) before big experiments.
- Every run in W&B with commit, config, dataset version and seed; one seed first, more only for
  report results.
- PRs reviewed by someone from the other workstream.
- Weekly: Monday planning (15 min), daily async status, Thursday metrics + error review with a
  10-minute teach-back (30 min), Friday full pipeline run on the golden set, rotating P1 → P4.
- Each role keeps a one-page "why" note in its folder: models compared, choice, numbers.

Gates: Fri Nov 27 golden set frozen + scoring command + a baseline per role; Sun Dec 6 each pair's
headline comparison with one seed, no new ideas after; Dec 7–13 seeds, integration, report, poster;
Dec 14–16 buffer.

## Consequences
- Every Team 1 member trains and compares models and owns one systems piece.
- Dependencies stay inside each pair (shared RF-DETR training script, shared MEVID loader). Across
  pairs, the only link is the re-ID interface.
- The golden test set is the one shared week-1 dependency; P2 coordinates it.
- Serving is the systems piece most likely to grow; if it does, the dashboard moves from P1 to P2.
- P1–P3 owners are picked at kickoff; the final roles are in the report's contribution statement (this
  record stays as written).
