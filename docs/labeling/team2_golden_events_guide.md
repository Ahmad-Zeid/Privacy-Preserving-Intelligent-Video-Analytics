# Labeling guide: Team 2 golden events

For whoever labels Team 2's golden events: the behavioral events in the golden clips, written as the
answer key that `evaluation/team2/score.py` scores the event engine against, in the format of
[`evaluation/team2/GOLDEN_EVENTS.md`](../../evaluation/team2/GOLDEN_EVENTS.md). Why these clips:
[decision 0008](../decisions/0008-golden-test-set-sampling.md) ("Proposal for Team 2"). Event types,
thresholds and matching come from [`configs/indicators.yaml`](../../configs/indicators.yaml), so the
labels describe the same events the engine is built to find.

Each rule says where it comes from:

- **[Indicators]**: `configs/indicators.yaml` and the event engine in `behavior/events/`.
- **[Scorer]**: `evaluation/common/event_matching.py`, used by `evaluation/team2/score.py`.
- **[Project]**: our own choice for this set, with the reason.

> **Quick rules** (details in §2)
>
> - Only **backpack, handbag, suitcase**: the bag classes Team 1's detector finds.
> - A bag needs an **owner seen in the clip**; bags already there with no owner are background.
> - **Start = when the situation begins** (the owner walks away), not when the alarm would fire.
> - **End = when it stops** (owner back, bag moved, or clip end).
> - Only stretches that last **at least 10 s** count as unattended or abandoned.
> - When unsure, write the row and say why in the note.

## 1. What you get

- **8 whole clips (5 min each)**, decision 0008's proposal: the 6 tracking clips of golden B
  ([`data/splits/golden_tracking_windows.csv`](../../data/splits/golden_tracking_windows.csv)) and
  the 2 event clips of golden C ([`data/splits/golden_events.csv`](../../data/splits/golden_events.csv)).
  Events last longer than B's 10 s windows, so the whole clips are labeled **[Project]**.
- Labeling copies of the videos: MEVA's `.r13.avi`, re-encoded to small `.mp4` with the time in
  seconds since the clip start burned into the top-left corner, so `t_start` and `t_end` are read
  off the frame. Made in Colab (download from MEVA's public S3 bucket, `ffmpeg drawtext` with
  `%{pts\:flt}`); they live only on Drive, never in git
  ([decision 0003](../decisions/0003-data-and-experiment-storage.md)).

## 2. Event rules

Scope **[Project]**: the 4 object events. The 3 zone events (`object_left_in_zone`,
`restricted_zone_entry`, `loitering`) need zone polygons, and `configs/zones/` has none for the MEVA
cameras yet, so they are not labeled.

1. **Bags only [Project].** Only backpacks, handbags and suitcases (shopping bags count as handbag),
   the bag classes of golden A/B and of the detector. Coats, jackets, tools and boxes are never
   tracked, so the engine cannot fire on them and labeling them would count misses no system could
   avoid. A bag left together with a coat counts because of the bag.
2. **Owner [Project].** The owner is the person seen carrying or wearing the bag, or clearly using it
   (sitting with it, taking things out). After a handoff the receiver is the owner. A bag already in
   the scene at the start whose owner is never seen has no owner: no unattended, abandoned or
   taken-by-non-owner events on it. Picking up such a bag is not an event (say so in the note).
3. **`unattended_object` [Indicators].** The owner is more than **2 m** from the still bag, or out of
   view, for at least **10 s**. Start: the moment the owner gets past 2 m (`abandoned.py` sets the
   start to when the owner left, not when the rule fires). End: the owner is back within 2 m, anyone
   touches or moves the bag, or the clip ends.
4. **`abandoned_object` [Indicators].** The same with **3 m**. A bag that is abandoned is almost always
   unattended too (more than 3 m is more than 2 m), with a slightly later start: an unattended stretch
   that becomes abandoned is **one of each**, as the engine reports both (GOLDEN_EVENTS.md).
5. **`handoff` [Indicators].** Two people touch the bag together, then the receiver keeps it or carries
   it away. Start: both first touch it. End: the giver lets go. A handoff that ends with the receiver
   walking off is one `handoff`, not also a `taken_by_non_owner` (GOLDEN_EVENTS.md).
6. **`taken_by_non_owner` [Indicators].** Someone who is not the owner moves the bag at least about
   0.5 m without a handoff. Start: they start moving it. End: they let go, leave the view with it, or
   the clip ends.
7. **Distances by eye [Project].** There is no ruler in the video: an adult is about 1.7 m tall and a
   walking step about 0.7 m, so 2 m is about 3 steps and 3 m about 4 to 5. Measure along the floor,
   from the owner's feet to the spot under the bag.
8. **Short interruptions [Indicators].** Gaps under about 1 s (someone walks in front of the bag, the
   owner steps close for a moment) do not end an event, as the engine's `max_gap_s` / `min_off_s`.
9. **Unsure cases [Project].** Write the row and say why in the note ("borderline distance",
   "owner unclear", "bag partly hidden"). Dropping a doubtful row later is easier than finding a
   missed one.

## 3. How to label

1. Before starting a clip, pause at 0 s and list every bag and its owner, if seen. Bags carried or worn
   the whole time can never be an event; watch only bags that are put down or touched by two people.
2. Watch the whole clip once, then go back to each bag moment and find start and end frame by frame
   (VLC: `E`), reading the seconds in the corner.
3. One row per event in a CSV sheet with the columns `clip,type,t_start,t_end,note`: `clip` is the clip
   name as in the split files, `type` an indicator key, times in seconds from the clip start.
4. A clip with no events gets no rows; the converter still lists it as labeled with "no events".
5. Checklist against misses: MEVA's own activity annotations (`person_puts_down_object`,
   `person_picks_up_object`, `person_transfers_object`, `person_abandons_package`) mark moments worth
   a second look. They are human labels, not model outputs, so this keeps decision 0010's separation;
   the event label is still decided by watching.
6. Log active minutes per clip in `team2_golden_events/Team2_golden_events_timing_log.xlsx`, as for golden A and B.

## 4. Ground truth and scoring

`evaluation/team2/golden_events.py` turns the sheet into `events.jsonl` (`contracts/schemas.py`
`Event`): `video_id` = the clip name, spelled as `perception/run.py` names videos (file name without
`.r13...`); `confidence` 1.0; `evidence.rule` = `human_label` with `annotator` and `note` in
`evidence.values`, as GOLDEN_EVENTS.md specifies. Next to the output it writes `<out>.clips.txt`, the
8 labeled clips including those with no event, so predictions on them count as false positives.
It refuses a sheet with an unknown clip or type or impossible times, validates every record, and scores
the labels against themselves with `evaluation.team2.score` (must give F1 1.0) before writing.

```
python -m evaluation.team2.golden_events team2_golden_events_labels.csv \
    --out team2_golden_events.jsonl --annotator Mariam
python -m contracts.validate events team2_golden_events.jsonl
python -m evaluation.team2.score --true-events team2_golden_events.jsonl --pred-events PRED.jsonl
```

Matching **[Scorer]**: same `video_id` and `type`, start within ±2 s
(`event_match_tolerance_s`); track IDs are not compared, and the end time is reported as an error
only. So the start must be exact to about a second; the end may be rougher.

The sheet and the `events.jsonl` live on the shared Drive in `faceblind-va/data/labels/team2_golden_events/`,
never in git. The sheet is the original: fix labels there and rebuild, never edit the `.jsonl`.

## 5. What happened

- Labeled by one person (Mariam), December 2026: **11 events in 4 of the 8 clips**. G331 (bus): 3
  unattended + 3 abandoned. G330 (school, clip C): 1 taken by non-owner, 1 unattended + 1 abandoned
  (clip C lists the moment at 03:55; the bag is left at 04:09). G436 (hospital): 1 handoff. G508 (bus):
  1 unattended marked borderline. G340, G419, G299 and G638: no events (G299: bags on the bleachers
  from the start, owners never seen; G638: a jacket handed over, not a bag).
- Unattended and abandoned overlapping: both rows, settled by GOLDEN_EVENTS.md.
- **Open questions for Team 2** (decide before scoring, then record here):
  1. G508's borderline row: keep or drop?
  2. Indirect handoffs (a bag deliberately left at someone's feet, no joint contact): `handoff` or
     not? None in this set; the rule matters if more clips are labeled.
