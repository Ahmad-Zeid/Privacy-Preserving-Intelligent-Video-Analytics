# Golden event clips: label audit and the held-out event evaluation (D5, D6), 2026-12-13

**D6 added the same evening (§3):** Team 1's delivered golden tracks, verified, scored once at `08ab1cf`.

**Held-out results.** The 8 golden event clips of decision 0008 (6 tracking clips of part B, 2 hand-picked
event clips of part C) were scored once, after the code and configs were committed (`b4f53fe`). No threshold,
model or rule was chosen or changed on them before or after. Decision 0010 governs the action *test split*
and is still Proposed; its rule 4 leaves event scoring on the golden clips to decision 0008, so this run
does not depend on it.

| | |
|---|---|
| Labels | Mariam (P2), `team2_golden_events_labels.csv` → `team2_golden_events.jsonl` (+ `.clips.txt`), shared Drive folder `team2_golden_events/`, written 2026-12-13 13:20–13:21. SHA-256: CSV `b7ae429b…`, jsonl `7cf353e2…`, clips `3dc9f8aa…` |
| Label rules | `docs/labeling/team2_golden_events_guide.md` and converter `evaluation/team2/golden_events.py`, branch `origin/mariam/team2-golden-events` @ `3f98747` (not merged) |
| MEVA annotations | `activities/types/geom.yml` of the 8 clips from P1's Drive copy of MEVA's annotation repository (24 files; hashes in the run folder) |
| Audit | `evaluation/team2/golden_audit.py` → `outputs/p1-golden-audit/golden_audit.json`, `meva_transfers.json` |
| Run | `evaluation/team2/golden_eval.py` at `b4f53fe`, `python -W error::UserWarning` → `outputs/p1-golden-events/golden_eval.json` (+ `gt_object_coverage.json`, `fp_vs_meva.json`, `runs/`) |
| Ownership | P3's pair transformer `outputs/ownership_models/transformer-s0/model.pt` (sha256 `cc3e8fd1…`), threshold 0.3, switch hold 0.5 s (`configs/ownership/pipeline.yaml`); rules as baseline |
| Matching | `evaluation/team2/score.py`: same clip and type, start within ±2.0 s, one-to-one per (clip, type) (a second prediction of the same event is a false positive), track ids not compared. Micro = TP/FP/FN pooled over the 4 scored types; macro = mean F1 over the 4 scored types (all 4 have support) |

## 1. Label audit

**Independence.** The labels were written by watching the clips (guide §3), with MEVA's own human
activity labels as a checklist of moments to re-check, as decision 0010 rule 4 allows. No model output of
ours existed for these clips when they were labelled: every earlier real-data run refused golden clips
(`meva_events.check_validation_only`), and the first pipeline run on them is the one below (14:24, after
the labels' 13:21 upload). The audit itself reads no pipeline output.

**Format and consistency: 0 errors.**

- The clip list is exactly decision 0008's 8 golden event clips. All clips are 300 s, taken from the clip
  names.
- All 11 rows have a known clip and indicator type and satisfy 0 ≤ t_start ≤ t_end ≤ 300 s. There are no
  duplicates.
- Every record is a valid `Event` with `evidence.rule = human_label`.
- `events.jsonl` equals the CSV row for row (clip, type, start, end and note), so Mariam's converter
  reproduces her sheet.
- **Unattended and abandoned coexist as separate events**, as the engine reports them. Each of the 4
  abandoned stretches lies inside an unattended stretch of the same clip that starts no later (> 3 m
  implies > 2 m).
- Every unattended or abandoned stretch lasts at least `min_duration_s` (10 s), or runs to the end of the
  clip.
- **Coverage:** 4 of the 7 indicators have support. The 3 zone indicators cannot be scored, because none
  of the 8 cameras has a `configs/zones/<camera>.yaml`. They were therefore not labelled; this follows the
  guide's scope and was not added after seeing results.

| Clip (camera) | unattended | abandoned | handoff | taken by non-owner | total |
|---|---|---|---|---|---|
| G508 bus (B) | 1 | 0 | 0 | 0 | 1 |
| G340 bus (B) | 0 | 0 | 0 | 0 | 0 |
| G436 hospital (B) | 0 | 0 | 1 | 0 | 1 |
| G299 school (B) | 0 | 0 | 0 | 0 | 0 |
| G419 school (B) | 0 | 0 | 0 | 0 | 0 |
| G638 school (B) | 0 | 0 | 0 | 0 | 0 |
| G330 school (C) | 1 | 1 | 0 | 1 | 3 |
| G331 bus (C) | 3 | 3 | 0 | 0 | 6 |
| **Total** | **5** | **4** | **1** | **1** | **11** |

9 of the 11 events (and 9 of 9 unattended/abandoned) are in the two hand-picked clips of part C, which
decision 0008 says to report apart; parts B and C are listed separately in §2.

**Cross-check against MEVA's independent human labels.** Agreement here supports the labels; it was not
used to change them.

- **G436 handoff** at 178 s: MEVA has `person_transfers_object` at 180.1–182.1 s, with a `bag` and two
  people.
- **G330 taken by non-owner** at 78 s: MEVA has `person_picks_up_object` at 77.6 s and 78.0 s.
- **Handoff completeness:** MEVA lists 12 transfers in the 8 clips, and only one involves an object it
  types as a bag: the labelled G436 handoff. Seven involve `other` objects (MEVA's catch-all: jackets,
  papers, tools), and four have no object annotated.
  - The guide restricts labels to bags, because Team 1's detector only finds bags.
  - So no bag handoff in MEVA is missing from the labels.

**For human review (not resolved here):**

1. G508 unattended 100–118 s, note "borderline distance, may be under 2 m". The guide lists it as open
   question 1 (keep or drop). It is **kept** in the scoring below, because dropping it after seeing
   results would be selection on held-out data. Whether it is kept or dropped changes neither the D5
   result (it is missed either way) nor any F1 above 0.
2. G330 abandoned / unattended at 249 / 251 s. Decision 0008 lists this moment at "~03:55"; the annotator
   places the leaving at 04:09 and says why in the note. Matching uses ±2 s, so the label's start time is
   the one that counts.
3. Five of the 11 events end at the clip end (300 s). Their true end is censored, so end-time errors are
   not meaningful for them.
4. One annotator, no second labeller. No agreement figure exists, so label noise cannot be bounded.

## 2. D5: the pipeline on ground-truth boxes

Decision 0008 has no hand-corrected tracks for whole golden clips: golden B labelled 10-s windows, and
none of them contains a labelled event. The only ground-truth boxes for the whole clips are MEVA's
`geom.yml`, which `meva_pairs` turns into tracks (same converter as P3's training data; no keypoints, so
the action model adds no evidence; `actions_model: null` in the run).

| Ownership | TP | FP | FN | Precision | Recall | F1 (micro) | F1 (macro, 4 types) |
|---|---|---|---|---|---|---|---|
| transformer (0.3, 0.5 s) | 0 | 17 | 11 | 0.00 | 0.00 (95 % CI 0–0.26) | 0.00 | 0.00 |
| rules | 0 | 5 | 11 | 0.00 | 0.00 (0–0.26) | 0.00 | 0.00 |

| Type | Support | Transformer pred / TP | Rules pred / TP |
|---|---|---|---|
| unattended_object | 5 | 0 / 0 | 0 / 0 |
| abandoned_object | 4 | 0 / 0 | 0 / 0 |
| handoff | 1 | 16 / 0 | 5 / 0 |
| taken_by_non_owner | 1 | 1 / 0 | 0 / 0 |

Per part:

- **Part B** (6 clips, 2 events): transformer 0 TP, 6 FP (G508 1, G436 5); rules 0 TP, 3 FP (G436 2,
  G638 1).
- **Part C** (2 clips, 9 events): transformer 0 TP, 11 FP, all in G330; rules 0 TP, 2 FP, also in G330.

**Why: MEVA's boxes do not show the labelled objects for long enough.** MEVA boxes a person or object
only while one of its own activities involves it. The share of each labelled interval in which MEVA boxes
any object:

- 0 % for 3 events: G508 unattended, and G331's first unattended/abandoned pair;
- 1–5 % for 4 events: G331's other two pairs;
- 18–23 % for 3 events: all of G330;
- 100 % for 1 event: the G436 handoff.

Unattended and abandoned need a still object observed for ≥ 10 s. With a box for at most 23 % of the
interval, the rule cannot hold for 10 s on any of the 9 unattended/abandoned labels, under any ownership
model. **These 9 labels cannot be evaluated on MEVA boxes**: they count as misses above, but they say
nothing about the behaviour models (`p1_golden_d5.png`, left).

**Case study, G436 handoff (178–182 s), the one fully boxed event.**

- **What MEVA boxes:** the bag (MEVA id 11) and both people (ids 9, 10), but only during MEVA's own
  transfer span, 180.1–182.1 s.
- **What the pipeline sees:** the bag first appears already overlapping the receiver.
- **Ownership output:** both models give it to person 10 at 180.5 s (transformer 0.45, rules 0.43,
  state `carried`). It then disappears at 183 s.
- **Why no handoff fires:** the rule needs an owner A, joint contact with B, then confirmation within
  3 s. A was never observed holding the bag, so the "handoff" in the boxes is the bag's first sighting.
- The miss comes from the 2-s box span, not from a decision of the ownership model.

**False positives: real interactions with out-of-scope objects.**

- **Object type:** 21 of the 22 false positives (16 / 17 transformer, 5 / 5 rules) are on MEVA `other`
  objects, which the labels exclude by scope.
- **Timing:** 19 of 22 start within 2 s of a MEVA human-labelled pick-up, put-down or transfer of that
  object (transformer 14 / 17, rules 5 / 5). That includes 3 of the 5 rule handoffs, which sit on MEVA
  transfers of `other` objects (G436 at 48 s, G638 at 259 s: the jacket the annotator excluded).
- **Interpretation:** the engine reacts to real exchanges, but of objects the golden set does not count.
- **Not done:** a bags-only rerun would fit this scope better, but deciding it after seeing held-out
  results would be post-hoc selection, so it was not run. The breakdown above is descriptive only.
- **Transformer vs rules:** the transformer predicts 3× as many handoffs as the rules (16 vs 5). On G330
  (478 person ids, 144 object ids in MEVA's boxes) it confirms many brief joint contacts. This agrees
  with P3's val result (transformer recall 0.68 vs rules 0.28, precision 0.32 vs 0.59).

**Golden B as an alternative input (checked 2026-12-13, not run).** Nour's hand-corrected golden B
tracks (`golden_B/ground_truth/GoldenB_{person,bag}-test/`, MOT format, 2026-12-06) cover one 10-s
window per tracking clip at 5 fps (`data/splits/golden_tracking_windows.csv`: G508 266–276 s, G340 14–24,
G436 262–272, G299 125–135, G419 239–249, G638 147–157). Neither part-B event lies in its window
(G508 unattended 100–118 s, G436 handoff 178–182 s), and a 10-s window is no longer than
`min_duration_s`, so no golden label can be scored on them. A corrected-input D5 is therefore not
possible with existing data; the MEVA-box result above stays the only D5.

**Conclusion for D5.** On MEVA's boxes, D5 is a structurally limited proxy, not the planned
"hand-corrected tracks" condition. A valid D5 needs whole-clip ground-truth tracks of the golden clips
with every bag boxed, and that does not exist. The 0 / 11 must not be read as the behaviour models'
accuracy: 9 of the 11 events are invisible in these boxes. What D5 does show is that the false positives
on `other` objects are real interactions, and that the transformer over-confirms handoffs in crowded
scenes, as on val.

## 3. D6: the pipeline on Team 1's tracks (run once, 2026-12-13)

**Held out, run once.** Team 1's tracks for the 8 golden clips, scored once at `08ab1cf` with the
same labels, scorer, ownership models and thresholds as D5. Nothing was chosen or changed after.

| | |
|---|---|
| Tracks | Ahmad (Team 1), shared folder `20261212-133f92b-golden.zip` (md5 `c9440a0b…`, 2026-12-13 21:48) with its own `run.json`; Ahmad's originals untouched. Copied to P1's Drive `tracks/team1-golden/` (rclone check: 9 / 9 files identical) |
| Provenance | `golden_tracks.verify_delivered` → `golden_tracks_verification.json`. Team 1 commit `133f92b`, `perception.yaml` sha256 `3f695213…`, detector `5c7b1b2d…`, re-ID `accab199…`, 10 fps: all equal to the frozen val run `20261212-133f92b` |
| Coverage, contract | 8 / 8 clips, `tracks` contract valid, frame coverage 1.000–1.001 of 3,000, max gap 0.1 s, keypoints on every person box. People 4–648 ids per clip; objects 6–442 |
| Run | `golden_eval.py` at `08ab1cf`, `-W error::UserWarning`, `--pred-tracks` the delivery, `--actions-model` W32-s0 (`best.pt` md5 `dbb8b7c1…`, same as Drive) → `outputs/p1-golden-events-d6/golden_eval.json` (16.7 min, CPU) |
| Analysis | `evaluation/team2/golden_d6_analysis.py` → `analysis.json`, figure `p1_golden_d6.png` (reads finished outputs only) |
| RGB fusion | Run separately on 2026-12-14 (§3.4): same TP / FP / FN, evidence values only. RGB scores on the golden tracks need a GPU (28,553 person windows) |

### 3.1 Results

| Run | Labels | TP | FP | FN | Precision | Recall | F1 (micro) | Macro F1 |
|---|---|---|---|---|---|---|---|---|
| D6, transformer (0.3, 0.5 s) | 11 | 0 | 170 | 11 | 0.000 | 0.000 | 0.000 | 0.000 |
| D6, rules | 11 | 1 | 70 | 10 | 0.014 | 0.091 | 0.024 | 0.019 |

| Indicator | Support | Transformer TP / FP | Rules TP / FP | Rules P (95 % CI) | Rules R (95 % CI) |
|---|---|---|---|---|---|
| unattended_object | 5 | 0 / 25 | 0 / 4 | 0.00 (0–0.49) | 0.00 (0–0.43) |
| abandoned_object | 4 | 0 / 29 | 1 / 22 | 0.04 (0.01–0.21) | 0.25 (0.05–0.70) |
| handoff | 1 | 0 / 78 | 0 / 16 | 0.00 (0–0.19) | 0.00 (0–0.79) |
| taken_by_non_owner | 1 | 0 / 38 | 0 / 28 | 0.00 (0–0.12) | 0.00 (0–0.79) |

- **The one true positive:** the rules find G331's abandoned handbag at 241.1 s (label 241.0 s; end error
  7.2 s). The transformer misses it: at 240.8 s it calls the same moment `taken_by_non_owner`.
- **Per clip:** no predictions on G419 and G340, which have no labels. G299 has no labels and gets 40
  transformer and 2 rule predictions. G331 (6 labels) gets 67 / 23, and G330 (3 labels) gets 42 / 28.
- With 11 labels, the intervals are wide. The supported claim is that precision is very low; recall
  is not well determined.

### 3.2 Failure analysis

1. **Right time, wrong type.** The transformer has a prediction of another scored type within ±2 s of 4
   of its 11 misses; the rules have one for 2 of their 10:
   - G436 handoff at 178 s: both models output `taken_by_non_owner` at 177.1 s. The ownership change is
     found at the right moment, but the receiver is not linked as the new owner first.
   - G330 abandoned at 251 s: both output `taken_by_non_owner` at 251.7 s.
   - G331 abandoned at 241 s: the transformer only (see above).
   - G330 `taken_by_non_owner` at 78 s: the transformer outputs `handoff` at 76.4 s.
2. **Near misses in time.** G331's bag left at 173–175 s is flagged by both models at 159 s, 14–16 s
   early, outside the ±2 s tolerance. G330's unattended bag at 249 s gets a transformer
   prediction 18 s late. These are timing failures, not detection failures.
3. **Static objects in an empty room (G299).** 20 of the transformer's 40 G299 predictions are on objects
   present from the first frame. The detector boxes 40 objects in this clip (most called `backpack`).
   The transformer gives them owners and then flags them as left. The rules raise 2 there.
4. **Over-confirmed transfers in crowds.** 78 transformer handoffs and 38 `taken_by_non_owner`, mostly
   in G331 (271 people, 442 object ids) and G330 (648 people, 263 objects). Fragmented object tracks
   produce new ownership episodes, and each episode can produce an alert. This matches what the val
   clips showed (30 abandoned and 15 unattended transformer alerts on fragmented bag tracks).
5. **Objects are no longer the bottleneck.** Every labelled interval has at least one Team 1 object
   box in 95–100 % of its frames (left panel of the figure; this does not show it is the labelled
   object, because the labels name none). In D5, MEVA boxed the objects of the 9 unattended and
   abandoned labels for at most 23 % of their intervals.
6. **False positives by object class:** transformer 102 backpack, 48 handbag, 20 suitcase; rules 46, 11,
   13. All are carried-object classes, unlike D5, where 21 / 22 were on MEVA `other` objects.

### 3.3 D5 vs D6: what can be compared

Same 11 labels, 8 clips, scorer and ownership models. Only the track source differs.

| Indicator | D5 transformer TP / FP | D6 transformer TP / FP | D5 rules TP / FP | D6 rules TP / FP | Comparable? |
|---|---|---|---|---|---|
| unattended_object | 0 / 0 | 0 / 25 | 0 / 0 | 0 / 4 | no: D5 could not see the objects (§4) |
| abandoned_object | 0 / 0 | 0 / 29 | 0 / 0 | 1 / 22 | no: same |
| handoff | 0 / 16 | 0 / 78 | 0 / 5 | 0 / 16 | yes |
| taken_by_non_owner | 0 / 1 | 0 / 38 | 0 / 0 | 0 / 28 | yes |

- On the two comparable types, real tracks multiply false positives: transformer 17 → 116, rules
  5 → 44. Recall stays 0 of 2.
- On the object types, D6 is the first evaluation at all. D5's "0 TP, 0 FP" means the objects were
  not there, not that the system was right. D5 is kept as run, at `b4f53fe`, in
  `outputs/p1-golden-events/`.
- D6 rescored only Team 1's tracks, because P1's local annotation copy has no `geom.yml`. D5's result is
  the original run and was not repeated.

### 3.4 RGB fusion (run once, 2026-12-14; P/R/F1 unchanged, as expected)

**Inputs.**
- Kaggle `golden` ran at `6f84b00`, 2026-12-13 23:13 → 2026-12-14 00:18. Driver status `ok`, 4/4
  cells, T4 GPU.
- It re-verified Ahmad's delivery: commit `133f92b`, same config and weights as the frozen val run,
  8/8 clips.
- Adapter parity on one val video (G638, 15-30-00), against P2's saved probabilities: argmax agreement
  22/22, mean |Δp| 0.0011, max 0.054. Checkpoint sha256 `2fb8f5a5…` is P2's model.
- It then scored every person window on the 8 golden clips with Team 1's blur: 28,553 windows,
  1.6 GPU hours.
- Every clip's `rgb_scores.jsonl` was checked:
  - its person ids exist in the delivered tracks;
  - probabilities are finite and sum to 1;
  - one row per (person, end time): 28,537 rows. 16 windows were built twice with the same key and
    scored once; the scorer refuses any unscored window.

**Run.** `golden_eval.py` with the command above, at `6124df8` (the event code is unchanged since
`08ab1cf`), into `outputs/p1-golden-events-d6-rgb/` (35 min, CPU). The keypoint-only D6 in
`outputs/p1-golden-events-d6/` is kept as run.

**Result** (`d6_rgb_vs_keypoint.json` in the RGB run's folder):

| | Rules | Transformer |
|---|---|---|
| TP / FP / FN | 1 / 70 / 10 (same) | 0 / 170 / 11 (same) |
| Events identical except `model_scores` | 71 / 71 | 170 / 170 |
| Events carrying an action score | 52 (same) | 159 (same) |
| Change in action score, fused − keypoint | mean −0.000, range −0.50 to +0.49 (80 scores) | mean +0.000, range −0.50 to +0.49 (197 scores) |

- **Why nothing moved.** The indicators fire from ownership and object state
  (`behavior/events/engine.py`). The action model only adds a score to `evidence.model_scores`. This
  is by design: no indicator threshold reads an action probability. So D6 measures ownership and
  tracking, not action recognition.
- **What fusion changes in the evidence** (rules; transformer similar):
  - handoff `action:transfer` 0.33 → 0.45 mean;
  - taken_by_non_owner `action:carry` 0.84 → 0.65 and `action:pick_up` 0.08 → 0.18;
  - left-object `action:put_down` 0.08 → 0.16.
  - On val, fusion is the better action model (§4 of `p1-final-results.md`). Here 70 of 71 rule
    events are false positives, so no claim is possible about whether the fused evidence separates
    true events better.
- **The one true positive** (G331 abandoned bag, 241.1 s): `action:put_down` is 0.21 from the
  keypoint model and 0.11 fused. Neither model sees a clear put-down at the moment the rule fires.
  The rule fires when the owner moves away, after the drop. This is one event, and nothing
  general follows from it.
- **Not done, on purpose:** using fused action scores to gate or confirm events. The rule would be
  designed on these 8 clips, which are the held-out set.

## 4. What the indicators can and cannot say here

| Indicator | Golden support | D5 (MEVA boxes) | Status |
|---|---|---|---|
| unattended_object | 5 | 0 TP; object boxed ≤ 23 % of every interval | **cannot be evaluated** on MEVA boxes; D6: 0 / 5 (rules 4 FP, transformer 25) |
| abandoned_object | 4 | 0 TP; same | **cannot be evaluated** on MEVA boxes; D6: rules 1 / 4 (22 FP), transformer 0 / 4 (29 FP) |
| handoff | 1 | 0 TP; 16 / 5 FP (21 / 22 FPs overall on `other` objects) | evaluated: missed (box-span artefact) and false positives in exhaustively labelled footage (in scope: bags only) |
| taken_by_non_owner | 1 | 0 TP; 1 / 0 FP | evaluated on a 3-s event the boxes cover 23 % of: missed |
| object_left_in_zone, restricted_zone_entry, loitering | not labelled | predictions none (no zones loaded) | **cannot be evaluated**: no zone files for the MEVA cameras |
