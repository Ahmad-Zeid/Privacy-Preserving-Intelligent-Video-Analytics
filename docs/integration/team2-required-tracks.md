# MEVA clips for which Team 2 needs Team 1's `tracks.jsonl`

- **Date:** 2026-12-12
- **From:** Team 2, @HananZ29 (P1). **For:** Team 1 (P4 pipeline, @Ahmad-Zeid)
- **Sources checked:** `data/splits/` (action split v2, df71769; detector lists; golden manifests of
  decision 0008), decisions 0008 and 0010, `contracts/schemas.py`, `configs/perception.yaml`, the
  Team 2 Work Plan (Nov 26), `docs/results/p1-audit-2026-12-08.md` §7b. Every clip below is listed in
  those files and exists at the path given in MEVA's public bucket (checked 2026-12-12).

## Summary

We need **3 clips** for the final evaluation and integration. A further **8 clips** are the
smallest set for the detector-box diagnostic, and 15 more are optional. That is far less than MEVA,
the test split or the validation split.

| Tier | Clips | Video | Sampled frames at 10 fps | Used for |
|---|---|---|---|---|
| **Mandatory: final event evaluation** | G330, G331 (golden C, held out) | 10 min | 6,000 | End-to-end event P/R/F1 on Team 1's tracks (Work Plan D6) |
| **Mandatory: integration** | V01 (validation) | 5 min | 3,000 | Pipeline check before any golden clip is run |
| Diagnostic: smallest set | V02–V09 (validation) | 40 min | 24,000 | Detector-box shift (audit §7b), pose parity with Team 1 (Work Plan, "Pose source") |
| Diagnostic: optional | V10–V24 (validation) | 75 min | 45,000 | Same measurement with tighter intervals |
| Optional, only if Team 2 asks again | 6 golden B clips (held out) | 30 min | 18,000 | Golden events on B clips, only if Team 2 adopts the 0008 proposal |

**Not requested:** the rest of MEVA; train; the 200 test-split clips (action models are scored on
poses from ground-truth boxes under 0010, so they need no Team 1 tracks); the other 125 validation
clips. The rules-on-ground-truth baseline (D5) uses MEVA's own boxes (`behavior/ownership/meva_pairs.py`).

## 1. Mandatory: the two golden event clips (held out)

These match `data/splits/golden_events.csv` (decision 0008 part C). Both clips are in
`detector_test.txt` and `golden_clips.txt`, and in neither `train.csv` nor `val.csv`.

| Clip ID (= `video_id`) | Video file | Relative path in `s3://mevadata-public-01/drops-123-r13/` | Event (manifest) |
|---|---|---|---|
| `2018-03-11.13-55-00.14-00-00.school.G330` | `2018-03-11.13-55-00.14-00-00.school.G330.r13.avi` | `2018-03-11/14/2018-03-11.13-55-00.14-00-00.school.G330.r13.avi` | ~03:55, bag and coat left on the benches (abandoned) |
| `2018-03-07.11-00-00.11-05-00.bus.G331` | `2018-03-07.11-00-00.11-05-00.bus.G331.r13.avi` | `2018-03-07/11/2018-03-07.11-00-00.11-05-00.bus.G331.r13.avi` | ~02:57, suitcase left, owner returns (unattended) |

On the shared Drive the files are `$DATA_ROOT/meva/<video file>` (`build_manifest.py`).
The G330 file is in the `14/` hour folder (the hour the clip ends), not `13/`.

**Use the full clip ID.** The cameras G330 and G331 also film other clips that are in the validation
split, for example V02 `2018-03-05.13-15-01.13-20-01.bus.G331` and V13
`2018-03-15.15-35-00.15-40-00.school.G330`. These are different videos, so a camera number alone does not identify a clip.

## 2. Validation clips: integration (V01) and detector-box diagnostic (V02–V24)

**Why validation clips are needed.** P1's keypoint model was trained on poses from MEVA's
ground-truth boxes. In the pipeline it will get poses from Team 1's detector boxes. Audit §7b
requires us to measure that gap on validation clips and never on test or golden clips. The
measurement:
1. Match Team 1 person tracks to MEVA ground-truth boxes (IoU ≥ 0.5).
2. Compare the keypoints (OKS-style, scaled by box size) and the share of windows with a matched
   track.
3. Compare keypoint-model macro-F1 on detector-track windows with macro-F1 on ground-truth windows.

The same tracks let us debug the pipeline (V01) and check that Team 1's `kpts` match P1's pose
settings, without touching held-out clips.

**How the clips were chosen.** We chose them before running anything, using clip names and MEVA
label counts only. No model output from test, golden or validation was used.
- Pool: the 149 clips in `detector_valid.txt`. All of them are in action-split `val.csv` and none is
  in `golden_clips.txt`. The other 116 `val.csv` clips are left out: they hold only enter/exit
  windows and are not in any detector list.
- Order: a random order within each site, seeded with `random.Random("2026-team2-val-tracks-<site>")`
  (seed 2026 from `configs/labeling/golden_sample.yaml`). Sites are interleaved in proportion to
  their size with `site_sequence` from `perception/labeling/golden_sample.py`, the same allocation
  as decision 0008. As in 0008, any first N clips form a smaller sample that is still random and
  still proportional by site.
- Where to stop, fixed before any measurement:
  - **V01–V09** is the smallest prefix with at least 5 windows in each of the 8 classes: 110 windows.
  - **V01–V24** is the smallest prefix with at least 375 windows and at least 10 per class: 699
    windows. With 375 paired windows, a 0.05 macro-F1 drop (the "material" threshold of audit §7b)
    is about 2.5 standard errors, if we assume about 15 % of windows change prediction.
  - Please deliver in order. Stopping after V09, or at any later clip, still gives a valid sample.

| # | Clip ID (= `video_id`) | Site | Relative path in `s3://mevadata-public-01/drops-123-r13/` | `val.csv` windows |
|---|---|---|---|---|
| **V01** (integration) | `2018-03-15.15-40-01.15-45-01.school.G328` | school | `2018-03-15/15/2018-03-15.15-40-01.15-45-01.school.G328.r13.avi` | 4 |
| V02 | `2018-03-05.13-15-01.13-20-01.bus.G331` | bus | `2018-03-05/13/2018-03-05.13-15-01.13-20-01.bus.G331.r13.avi` | 21 |
| V03 | `2018-03-15.15-45-00.15-50-00.school.G424` | school | `2018-03-15/15/2018-03-15.15-45-00.15-50-00.school.G424.r13.avi` | 16 |
| V04 | `2018-03-15.15-35-06.15-40-06.hospital.G341` | hospital | `2018-03-15/15/2018-03-15.15-35-06.15-40-06.hospital.G341.r13.avi` | 13 |
| V05 | `2018-03-15.15-15-00.15-20-00.school.G299` | school | `2018-03-15/15/2018-03-15.15-15-00.15-20-00.school.G299.r13.avi` | 1 |
| V06 | `2018-03-15.15-10-00.15-15-00.school.G423` | school | `2018-03-15/15/2018-03-15.15-10-00.15-15-00.school.G423.r13.avi` | 13 |
| V07 | `2018-03-15.15-05-00.15-10-00.bus.G508` | bus | `2018-03-15/15/2018-03-15.15-05-00.15-10-00.bus.G508.r13.avi` | 10 |
| V08 | `2018-03-15.15-00-00.15-05-00.school.G424` | school | `2018-03-15/15/2018-03-15.15-00-00.15-05-00.school.G424.r13.avi` | 10 |
| V09 | `2018-03-15.15-30-00.15-35-00.school.G638` | school | `2018-03-15/15/2018-03-15.15-30-00.15-35-00.school.G638.r13.avi` | 22 |
| *V10* | `2018-03-15.15-45-07.15-50-07.hospital.G301` | hospital | `2018-03-15/15/2018-03-15.15-45-07.15-50-07.hospital.G301.r13.avi` | 1 |
| *V11* | `2018-03-15.15-40-01.15-45-01.bus.G506` | bus | `2018-03-15/15/2018-03-15.15-40-01.15-45-01.bus.G506.r13.avi` | 5 |
| *V12* | `2018-03-15.15-10-00.15-15-00.school.G638` | school | `2018-03-15/15/2018-03-15.15-10-00.15-15-00.school.G638.r13.avi` | 14 |
| *V13* | `2018-03-15.15-35-00.15-40-00.school.G330` | school | `2018-03-15/15/2018-03-15.15-35-00.15-40-00.school.G330.r13.avi` | 6 |
| *V14* | `2018-03-15.15-50-01.15-55-01.bus.G506` | bus | `2018-03-15/15/2018-03-15.15-50-01.15-55-01.bus.G506.r13.avi` | 3 |
| *V15* | `2018-03-15.15-15-00.15-20-00.school.G424` | school | `2018-03-15/15/2018-03-15.15-15-00.15-20-00.school.G424.r13.avi` | 18 |
| *V16* | `2018-03-15.15-30-07.15-35-07.hospital.G436` | hospital | `2018-03-15/15/2018-03-15.15-30-07.15-35-07.hospital.G436.r13.avi` | 14 |
| *V17* | `2018-03-15.15-35-01.15-40-01.school.G328` | school | `2018-03-15/15/2018-03-15.15-35-01.15-40-01.school.G328.r13.avi` | 4 |
| *V18* | `2018-03-11.17-15-00.17-20-00.school.G421` | school | `2018-03-11/17/2018-03-11.17-15-00.17-20-00.school.G421.r13.avi` | 7 |
| *V19* | `2018-03-15.15-10-00.15-15-00.bus.G508` | bus | `2018-03-15/15/2018-03-15.15-10-00.15-15-00.bus.G508.r13.avi` | 13 |
| *V20* | `2018-03-15.15-45-00.15-50-00.school.G421` | school | `2018-03-15/15/2018-03-15.15-45-00.15-50-00.school.G421.r13.avi` | 116 |
| *V21* | `2018-03-15.15-15-00.15-20-00.school.G638` | school | `2018-03-15/15/2018-03-15.15-15-00.15-20-00.school.G638.r13.avi` | 27 |
| *V22* | `2018-03-15.15-05-06.15-10-06.hospital.G341` | hospital | `2018-03-15/15/2018-03-15.15-05-06.15-10-06.hospital.G341.r13.avi` | 18 |
| *V23* | `2018-03-05.13-20-00.13-25-00.bus.G506` | bus | `2018-03-05/13/2018-03-05.13-20-00.13-25-00.bus.G506.r13.avi` | 3 |
| *V24* | `2018-03-11.17-25-00.17-30-00.school.G299` | school | `2018-03-11/17/2018-03-11.17-25-00.17-30-00.school.G299.r13.avi` | 340 |

V10–V24 (in italics) are optional. Windows per class (pick_up, put_down, carry, transfer, sit_down,
stand_up, enter, exit):
- V01–V09: 10, 8, 6, 6, 7, 15, 23, 35.
- V01–V24: 162, 167, 127, 42, 28, 33, 69, 71.

V24 alone holds 340 of the 699 windows, so confidence intervals come from a bootstrap that resamples
clips, not windows.

Limitation: the detector may have been checkpoint-selected on `detector_valid.txt`, which would
make the detector-box gap measured here somewhat optimistic. We report it that way.

## 3. Optional: golden B clips (held out, only if Team 2 asks again)

Decision 0008 suggested scoring golden events on the 6 tracking clips too. That needed Team 2's
agreement, which has not been given: event labels exist only for golden C
(`evaluation/team2/GOLDEN_EVENTS.md`). **Please do not run these now.** If Team 2 adopts the proposal
before the event labels are frozen, we will ask for the full clips:
- `2018-03-07.10-55-00.11-00-00.bus.G508`
- `2018-03-07.16-50-00.16-55-00.bus.G340`
- `2018-03-07.11-10-00.11-15-00.hospital.G436`
- `2018-03-13.15-55-00.16-00-00.school.G299`
- `2018-03-07.10-55-01.11-00-01.school.G419`
- `2018-03-13.15-55-00.16-00-00.school.G638`

These are the clips in `golden_tracking_windows.csv`. All six exist in the bucket, in the hour folder
where each clip ends.

## 4. Required fields (contract v0.1, `contracts/schemas.py`; no change requested)

The file has one `TracksFrame` per sampled frame and must pass
`uv run python -m contracts.validate tracks <file>`.

| Field | Requirement for these clips |
|---|---|
| `video_id` | The clip ID exactly, as `perception.run` writes it by default (video file name without `.r13.avi`). Event matching in `evaluation/team2/score.py` depends on it |
| `frame` | Index in the original 30 fps video |
| `t` | `frame / source_fps` in seconds from the start of the video (not from an event or window) |
| `tracks[]` | Every sampled frame gets a record, including frames with no tracks (`"tracks": []`). Gaps must not be dropped: the event timers rely on them |
| `track_id` | Person and object IDs stay stable for the whole clip, after offline stitching (`tracking.stitch`, which rewrites the IDs). They are scoped to one video |
| `cls` | `person`, `backpack`, `handbag`, `suitcase` (`configs/perception.yaml` `detector.classes`) |
| `bbox` | `[x1, y1, x2, y2]` in pixels of the original video, for persons and bags |
| `score` | Detector confidence, 0–1 |
| `kpts` | **Required on every person track** (optional in the contract). 17 COCO keypoints as `[x, y, conf]`, from the RTMPose-m model and input size in `configs/perception.yaml` `privacy`. Keep low-confidence joints with their `conf` and do not threshold them out. P1's model and the detector-box comparison read them |
| `head_bbox` | Optional (the region that was blurred) |
| `floor_xy` | Optional. `null` is fine |

The sampling rate must be `sample_fps: 10`. P1's action model was trained at 10 fps
(`configs/actions/stgcn_pose.yaml`, `data.fps`), so another rate would put deployment on a different time scale from training.

## 5. Temporal coverage

**Whole clips, from `t = 0` to the end of the video (about 300 s each).** Do not cut to event
intervals or tracking windows, and do not pass `--start` or `--end`. The reasons:
- An unattended or abandoned event depends on what happened before it: who brought the bag, how long
  it rested and whether the owner left.
- A false positive anywhere in the clip counts in the event F1.
- The detector-box comparison needs tracks outside the MEVA activities too. Detector tracks exist
  there and ground-truth boxes do not (audit §7b).

## 6. Output files and layout (shared Drive, never git: AGENTS.md rule 2)

```
$DATA_ROOT/tracks/team1/<run_tag>/          # run_tag = <YYYYMMDD>-<perception commit short hash>
├── run.json                                # commit, perception.yaml (or its hash), detector and re-ID weights, date
├── val/
│   ├── 2018-03-15.15-40-01.15-45-01.school.G328/tracks.jsonl    # V01 first
│   └── <clip_id>/tracks.jsonl                                   # V02 … in table order
└── golden/                                 # held out; written once, after V01 is accepted
    ├── 2018-03-11.13-55-00.14-00-00.school.G330/tracks.jsonl
    └── 2018-03-07.11-00-00.11-05-00.bus.G331/tracks.jsonl
```

- The file is always `tracks.jsonl`, in a folder named exactly after the clip ID. This is the
  `<split>/<clip>/tracks.jsonl` layout that `meva_pairs.py` writes and that Team 2's ownership tools
  read.
- Golden tracks go in their own folder, so development runs pointed at `val/` never read them.
- Blurred videos are not needed.

## 7. Rules (decisions 0008 and 0010)

- **Order:** V01 → Team 2 checks it (contract, `video_id`, 10 fps, `kpts`, then `behavior.run`
  end to end) → golden G330 and G331. Further validation clips can follow in parallel.
- **One frozen run for golden.** Produce the golden tracks with the same commit and config as the
  validation tracks, recorded in `run.json`. Rerun only to fix a bug, and report the reason (as in
  0010 rule 2).
- **Separation.** Team 2 chooses nothing on golden tracks: no thresholds, zones, weights or models.
  Every development check uses `val/`. Golden tracks are read once, for the final event score
  (0008 part C, kept by 0010 rule 4). Event scoring on G330 and G331 does not wait for 0010 to be
  accepted. 0010 governs action-model test scoring, which needs none of these tracks.
- **Please confirm one point.** The comments in `configs/perception.yaml` (commit 0d036b8) say that
  bag-tracking and stitching settings were set by inspecting runs on "MEVA G331", including its
  abandoned bag. If that was the golden clip `2018-03-07.11-00-00.11-05-00.bus.G331`, Team 2 will
  report the G331 end-to-end score with that caveat.

## Reproduce the validation order

```bash
uv run python - <<'EOF'
import csv, collections, random
from perception.labeling.golden_sample import by_site, site_sequence
win = collections.Counter(r["clip_id"] for r in csv.DictReader(open("data/splits/val.csv")))
pool = [c.strip() for c in open("data/splits/detector_valid.txt") if c.strip() and win[c.strip()]]
groups = by_site(pool)
for s, cs in groups.items():
    random.Random(f"2026-team2-val-tracks-{s}").shuffle(cs)
nxt = dict.fromkeys(groups, 0)
for i, s in enumerate(site_sequence(len(pool), {k: len(v) for k, v in groups.items()})[:24], 1):
    print(f"V{i:02d}", groups[s][nxt[s]]); nxt[s] += 1
EOF
```
