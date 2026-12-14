# P4 results: the tracker, scored on golden set B

Ahmad Zeid (P4), Dec 2026. Code: `perception/tracking/`, `evaluation/team1/tracking_metrics.py`,
configs `configs/perception.yaml` (`tracking`) and `configs/tracking/golden_b_variants.yaml`.

## December 14 comparison on merged code

On the original Golden B footage, bag IDF1 rose from 72.75 to 74.31 and bag recall
rose from 70.70% to 73.46%. Person IDF1 fell by 0.04 points. ID switch counts stayed
the same for both groups.

We reran the previous tracker (`14aa8a5`, `+split`) and the merged tracker
(`8b5baad`, `+bag_continuity`) on six 10-second windows. Both used the same fine-tuned
RF-DETR Medium and DINOv2 ViT-S/14 weights, pose estimation and head blur. Each run
processed 600 frames at 10 fps and scored the same 300 labeled frames at 5 fps.
IDF1, HOTA, recall and precision are percentages. FP and FN count false positives and misses.

### Original footage

| Target | Revision | IDF1 | HOTA | Recall | Precision | ID switches | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| People | `14aa8a5` | 91.62 | 80.42 | 90.10 | 93.61 | 1 | 64 | 103 |
| People | `8b5baad` | 91.58 | 80.41 | 90.10 | 93.51 | 1 | 65 | 103 |
| Bags | `14aa8a5` | 72.75 | 65.28 | 70.70 | 77.30 | 4 | 158 | 223 |
| Bags | `8b5baad` | 74.31 | 67.60 | 73.46 | 77.42 | 4 | 163 | 202 |

The tracker waits for five sightings before confirming a bag. It can now restore up to four
earlier detections when each has a unique match in both directions. The new pass recovered
21 additional matches at the cost of five additional false positives and one more
fragmentation. No stationary pieces joined on these windows. Disabling bag recovery
at `8b5baad` reproduced the previous bag scores. The scored person tracks were identical
with bag recovery on and off.

### Simulated outages

We inserted two 10-second stretches of empty detections a third and two thirds of the way
through each window.
Only the tracker clock advanced. The scorer evaluated the original labeled frames.
This measures recovery after a loss of input. It cannot establish accuracy on real exits,
where a person or bag may move or change appearance while out of view.

| Target | Revision | IDF1 | HOTA | Recall | Precision | ID switches | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| People | `14aa8a5` | 66.27 | 66.37 | 87.69 | 93.73 | 18 | 61 | 128 |
| People | `8b5baad` | 67.86 | 67.52 | 87.69 | 93.73 | 16 | 61 | 128 |
| Bags | `14aa8a5` | 26.38 | 35.46 | 64.26 | 77.13 | 26 | 145 | 272 |
| Bags | `8b5baad` | 64.24 | 63.35 | 71.22 | 77.87 | 10 | 154 | 219 |

The person tracker prioritizes consecutive pieces of a return sequence and checks
multiple head-blurred views before accepting longer matches at the same location.
The bag tracker requires the same class, a stable location, strong evidence on each side
and no competing track at that spot. It adds no boxes during an outage.
Both avoided person switches came from G436. All 16 avoided bag switches came from
the G299 gym window. Only four of the six windows contain labeled bags.
The sample is small and earlier development used this benchmark, so these comparisons provide limited evidence about new cameras.
They do not measure ownership or event accuracy.

### Reproduction

We used CPU inference with seed 0 and the Golden B v1 labels from decision 0008.
The offline W&B runs in `faceblind-va` are `ixiwauh7` (previous) and `0ae3sprq` (merged).
The detector checkpoint was `rfdetr-m-pipeline-final-v1-s0/checkpoint_best_total.pth`
and the re-ID checkpoint was `dinov2-vits14-mevid-blur-s0/model.pth`.
The earlier revision used the same interruption function from `8b5baad` for the stress test.

To reproduce the merged scores, set `FACEBLIND_DETECTOR_WEIGHTS` to the detector checkpoint,
unset `FACEBLIND_REID_WEIGHTS` for the frozen comparison, and run the evaluator in the setup
section with the fine-tuned re-ID checkpoint. Read the `+bag_continuity` row. Run it again
with `--reentry-gap-s 10` for the separate stress test. The `+split` row at `8b5baad`
disables bag recovery but still includes the updated person tracker.

### Same-body merge (Dec 14, `a5c1da4`)

A final demo check on MEVA G331 (3:00-4:00) found a seated man under two person IDs for 17 s: a
full box (3) and a partial box (29) on the same body, with the IDs swapping between the boxes.
When 3 ended, his bag's owner had "left", and the bag was shown unattended, then abandoned, for
24 s while he sat beside it (no alert fired, but it was on screen). Stitching cannot join the two
(they overlap far longer than a hand-over), and the duplicate filter needs the same stronger box on
every frame. The new rule (`short_tracks.py::same_body_merges`, `tracking.same_body`) merges the
newer ID into the older one when, over at least 2 s of shared frames, the smaller box lies inside
the other (>= 90% of its area) in >= 90% of them, the non-head joints agree (median offset <= 5%
of the shorter box height), the older ID ends first, and neither ID pairs with anyone else.

- G331: 3 and 29 merge; bag 10 is carried or attended for the whole minute (before: 114 frames
  unattended, 129 abandoned). Events unchanged.
- G506 (2:00-5:00) and G330 (3:20-5:00, crowded): no pair qualifies, outputs unchanged.
- Golden B (`+same_body` row of `configs/tracking/golden_b_variants.yaml`): every score identical to
  `+bag_continuity`, on the original footage and with simulated outages (no pair qualifies).
  Output: `golden_B/dec14_same_body/metrics.json` (commit `a5c1da4`).

## Question

How well does the pipeline follow people and bags, keeping one ID per object, and what does each
part of the tracker add: per-group confidence bars, duplicate-box removal, a short wait
before a bag gets an ID, and re-ID with the
fine-tuned DINOv2 (online re-linking vs. offline stitching)?

## Setup

- **Data:** golden set B (decision 0008, labeled by Nour, PR #33): 6 held-out MEVA windows (3 school,
  2 bus, 1 hospital), 10 s each, 50 labeled frames at 5 fps. People: 25 tracks, 1,040 boxes, 1 ignore
  region. Bags: 18 tracks, 761 boxes (windows 2 and 5 have none).
- **What runs:** the real pipeline (RF-DETR medium COCO, RTMPose, head blur) at its own 10 fps on the
  original videos, once per window; then every tracker version on the same detections. Only the
  labeled frames are scored, in the labeled frames' pixels.
- **Scores:** `trackers.eval` (matches TrackEval). IDF1: share of boxes given the right identity.
  HOTA: detection and association together. MOTA: misses + false boxes + ID switches.
- **Re-ID:** DINOv2 ViT-S/14 fine-tuned on MEVID with heads blurred (PR #29, 20.6% mAP), or frozen.
- Command: `python -m perception.tracking.eval_golden_b --gt-root .../golden_B/ground_truth
  --videos-dir ... --out-dir ... --finetuned-weights .../model.pth`.

## Results (commit `3bb557c`, seed-free: the pipeline is deterministic)

Tracker code from #34; `metrics.json` of the command above records the commit, configs and scores.

| Tracker version | People IDF1 | People HOTA | Bags IDF1 | Bags HOTA | Bags recall | Bags precision | Bag ID switches |
|---|---|---|---|---|---|---|---|
| ByteTrack as on `main` (one 0.5 bar) | 86.5 | 73.3 | 4.0 | 6.6 | 2.1% | 42.1% | 0 |
| + bags start tracks at 0.2 | 86.5 | 73.3 | 37.0 | 33.3 | 26.4% | 76.7% | 9 |
| + one box per object (people IoU >= 0.9, bags >= 0.5) | 86.5 | 73.3 | 37.6 | 33.7 | 26.3% | 82.3% | 6 |
| + a bag must be seen 0.5 s before it gets an ID | 86.5 | 73.3 | 37.5 | 33.2 | 24.1% | 89.7% | 1 |
| + online re-linking (fine-tuned) | 86.5 | 73.3 | 37.5 | 33.2 | 24.1% | 89.7% | 1 |
| + offline stitching (frozen) | 86.5 | 73.3 | 37.5 | 33.2 | 24.1% | 89.7% | 1 |
| **+ offline stitching (fine-tuned): the pipeline** | **86.5** | **73.3** | **37.5** | **33.2** | 24.1% | **89.7%** | **1** |

People: MOTA 76.9, recall 78.5%, precision 98.4%, 3 ID switches (all in the crowded hospital window).

## What it shows

- **People are tracked well inside a window** (IDF1 86.5, 98% of person boxes correct). The 3 ID
  switches are all in the one crowded window.
- **Bags were nearly invisible to the tracker:** the COCO detector finds MEVA's small bags (10-30 px)
  in the right place but at confidence ~0.1-0.3, and the shared 0.5 bar started almost no bag track
  (IDF1 4.0, 2% of bag boxes found). Letting bags start at the detector's own bar (0.2) gives **9x
  the bag IDF1** (37.5 in the end) with *higher* precision. Lower bars (0.15, 0.1) find a few more bags but add
  more false ones (sweep: IDF1 ~38-40, precision 50-63%).
- **One bag, two boxes:** the detector often boxes one bag twice, as two kinds (handbag + suitcase),
  overlapping 50-90%. With weak bags let in, the two boxes take turns and the bag's ID keeps breaking
  (9 bag ID switches). Bags never sit inside each other, so for bags an overlap >= 0.5 is one object
  (people keep 0.9: in a crowd they really overlap up to ~0.8). With a 0.5 s wait before a new bag
  gets an ID, false bags fall from 61 to 21 and bag ID switches from 9 to 1, for the same IDF1.
- **Scores were not enough, the events decided it:** with the 0.2 bar alone, MEVA G331's abandoned
  bag (below) broke into 7 IDs, the owner link was lost and **its abandoned-object alert vanished**.
  Merging overlaps alone left 2 IDs, the wait alone 5; both together give one ID and the alert is
  back with the same times (191.4-204.1 s, 207.8-236.6 s), and still no alert in the G423 crowd.
- **Re-ID changes nothing on golden B, by construction:** in 10 s windows nobody leaves for longer
  than ByteTrack's 3 s memory and comes back, so neither re-linking nor stitching has anything to
  join (no join was made). Its effect is shown on longer footage below.
- **The bag ceiling is the detector:** even at the best bar ~75% of bag boxes are missed. A detector
  trained on MEVA (P1 SAM 3 pseudo-labels, P2 active learning) is the lever, not the tracker.

## Re-ID on longer footage: MEVA G331 (bus stop, 3:00-4:00)

No identity labels exist for this minute, so this is a checked case, not a score.

- A woman enters, puts her bag down, leaves on the right for 13 s, comes back, walks out of
  the left door for 20 s, and returns to her bag. ByteTrack gave her **3 IDs** (with the final settings 23, 39, 53): her bag's
  owner "left for good" and the bag stayed *abandoned* after she came back.
- **The fine-tuned model knows it is her:** whole-track similarity 0.92-0.95 between her pieces,
  <= 0.29 to anyone else. The online re-linker still missed her, because it decides once, on the
  new ID's first crop (half outside the picture: 0.76; in the doorway: 0.46; bar 0.80).
- **Offline stitching** compares whole track pieces (mean embedding of uncut crops) after the clip,
  only joins pieces never on screen together, and requires the match to beat, by 0.20, how alike
  each piece looks to people it surely is not (on screen at the same time). Result: one ID for her,
  and her bag goes back to *attended* when she returns. Also fixed: a 1 s break of a seated person.
- **Crowd check, MEVA G423 (school hallway, 2:20-3:20):** blurred strangers look alike there (up to
  0.90), the bar rises by itself, and stitching joins nothing. The frozen model's online re-linker
  made 3 wrong joins in the same minute.
- **Frozen vs. fine-tuned with stitching:** the frozen model also stays safe in the crowd but misses
  her. The fine-tuned model is what makes stitching work.

## Dec 12: ghost person tracks (found in the end-to-end run)

- **What happened:** the first end-to-end run with every trained model (fine-tuned DINOv2 stitching,
  Team 2's ownership transformer) on MEVA G331 3:00-4:00. While the woman bent to put her bag down,
  the detector drew a second, partial box on her for 0.2 s (IoU 0.35 with her real box). ByteTrack
  gave it its own id (28), seen in one sampled frame. The ownership transformer made 28 the bag's
  owner; since 28 never came back, the bag was "unattended / abandoned" under a person who does not
  exist. (The rules baseline kept her as owner.)
- **Fix:** after stitching, a person id seen for less than `tracking.min_track_seconds.person: 0.5`
  in the whole clip is removed from tracks.jsonl (`perception/tracking/short_tracks.py`). Not tuned:
  the shortest event timer is 10 s, so nobody on screen under half a second can matter to an event.
  On G331 it removed 3 of 16 person ids (25, 28, 29). Afterwards the transformer keeps her as owner:
  abandoned 191.4-204.1 s, unattended 206.5-238.4 s, attended when she is back at 238.5 s.
- **Golden B:** no change at all (variant `+drop_ghosts`, same detections, COCO detector): people
  IDF1 86.5 / HOTA 73.3, bags IDF1 37.5 / HOTA 33.2, the Dec 7 numbers reproduced exactly. In 10 s
  windows the labeled people are all on screen far longer than 0.5 s.

## Dec 12: golden B with P1's fine-tuned detector (commit `133f92b`)

Same tracker, same golden B, only the detector changed: P1's RF-DETR-M fine-tuned on SAM 3
pseudo-labels (`checkpoint_best_total.pth`, sha256 `5c7b1b2d3b02...`, 704 px) instead of COCO
RF-DETR-M. All six golden B clips are in `detector_test.txt`, so the detector never trained on them.
Re-ID: fine-tuned DINOv2. Full pipeline tracker (`+drop_ghosts`):

| | IDF1 | HOTA | MOTA | recall | precision | IDSW |
|---|---|---|---|---|---|---|
| People, COCO detector | 86.5 | 73.3 | 76.9 | 78.5 | 98.4 | 3 |
| People, fine-tuned detector | **91.6** | **80.4** | **83.8** | 90.1 | 93.6 | 1 |
| Bags, COCO detector | 37.5 | 33.2 | – | 24.1 | 89.7 | 1 |
| Bags, fine-tuned detector | **72.8** | **65.3** | 49.4 | 70.7 | 77.3 | 4 |

- **The detector was the bottleneck for bags.** The COCO model found one labeled bag box in four;
  the fine-tuned one finds seven in ten, and bag IDF1 almost doubles (37.5 -> 72.8). Precision drops
  (89.7 -> 77.3): it also boxes more things that are not labeled bags.
- **The bag tweaks matter less now.** They were tuned (Dec 7) to help a detector that kept losing
  bags. With the new detector, plain ByteTrack already gives bags IDF1 72.1 / HOTA 66.1; the full
  tracker gives 72.8 / 65.3 (better identity, slightly worse HOTA). Not re-tuned: golden B is a
  test set, and the difference is within noise for 300 labeled frames.
- **People:** recall 78.5 -> 90.1 (fewer missed people), precision 98.4 -> 93.6. Re-ID stitching
  and relinking change nothing on golden B with either detector (10 s windows have no long gaps to
  bridge); their effect shows on long footage (G331 above).
- Outputs: `$DATA_ROOT/golden_B/dec12_finetuned/`.

## Dec 13: ids that jump between people, and people lost without leaving (MEVA G506)

- **Found on:** the full pipeline on MEVA `2018-03-07.11-00-01.11-05-01.bus.G506` (test split, never
  used for training or tuning before; a bus-stop porch with two pillars and a bench). 154 person
  ids in 5 minutes. A man in red got 3 ids; the man sitting next to his bag got a new id when a
  woman sat down beside him, so his bag was raised "abandoned" while he sat there.
- **Why:** ByteTrack matches boxes by position only. (1) When a box changes shape (sitting down,
  half hidden by a pillar) the person gets a new id at the same spot: 37 of 154 ids started within
  3 s and half a body height of where another ended. (2) When two people cross, an id can jump to
  the other person (id 165: a man crouching behind a pillar, then the man in red). Stitching could
  not repair either: a jumped id holds two people, so it is "on screen together" with both and
  blocks their joins; and among lookalikes (road workers in yellow vests) the look rule refuses.
- **Fix** (`perception/tracking/stitch.py`, settings in `tracking.stitch`):
  - *split*: cut a piece where the mean look of 6 sampled crops before and after drops below 0.3
    (same person: ~0.9; id 165 at the jump: 0.07);
  - *near*: join a piece that starts <= 3 s after and <= half a body height from where another
    ended, if they look at least 0.5 alike (no stranger margin: the place rules out most strangers);
  - *hand-over*: an overlap of <= 0.5 s is one person's old and new id, not two people.
  Values set by reasoning (3 s = `lost_track_seconds`; 0.5 and 0.3 between the same-person and
  stranger similarities measured on G331), not tuned on G506.
- **Golden B:** no change at all (variants `+handover+near`, `+split`): its 10 s windows have no such
  cases. So golden B neither confirms nor refutes the gain; the evidence is the long clip below.
- **G506 after the fix:** the man in red keeps id 109 from 2:01 to 4:50; the bench owner keeps his
  bag; the false "abandoned" alert is gone (8 events -> 4). 13 cuts, 33 joins; person ids 154 -> 141
  (most of the rest are small, distant road workers). Every join checked by eye was right.
- **Caveat:** G506 is no longer unseen for the tracker (I looked at it while fixing). Report the
  tracker on another clip, and use golden B for numbers.

## Limits

- 6 windows, 25 people, 18 bags: differences of a few points are noise; bag scores come from 4
  windows. The windows are too short to score re-ID (see above).
- The bag settings (bar 0.2, overlap 0.5, 0.5 s wait) were chosen with golden B and G331 in view (a
  14-setting sweep of bag bars, then 8 settings scored on golden B and G331/G423 together). They are
  round values (0.2 is the detector's own threshold), not fitted decimals; still, a fresh labeled clip
  would be the clean check.
- Stitching's two numbers (0.75, 0.20) were set on G331 and G423, then checked on golden B (no join,
  no harm). Its success on G331 has a small margin (0.225 vs 0.20).
- Stitching needs the whole clip: fine for uploaded recordings (the brief); a live camera would use
  the online re-linker.
- The golden B drafts came from our own ByteTrack before hand correction, which could slightly favour
  ByteTrack-like output.
- MEVA is the same facility as training and test (in-domain).
