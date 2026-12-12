# perception/active_learning/ — active learning for RF-DETR (P2)

Which frames should a person correct to fine-tune RF-DETR the most for the least labeling time? This
folder holds experiment **al-v1**: three ways of picking frames, plus a control, compared on the golden
test set. Driver notebook: [`notebooks/team1/ns-active-learning.ipynb`](../../notebooks/team1/ns-active-learning.ipynb).
Nothing from Drive (frames, labels, weights, results) goes into git.

## Golden test sets

Golden sets are hand-labeled test data. They are frozen: never train on them, never pick models with
them, and never edit their folders on Drive. Full layout, checksums and the annotation datasheet:
[data/README.md → Shared Drive layout](../../data/README.md#shared-drive-layout).

| Set | What | Drive (`faceblind-va/data/`) | Built by |
|---|---|---|---|
| A (detection) | 100 frames from 100 test clips (one per clip), 4 classes: person, backpack, handbag, suitcase | `labels/golden_A/` (answer key: `ground_truth/test/_annotations.coco.json`) | `perception/labeling/golden_sample.py`, `golden_prelabels.py`, `golden_truth.py`; notebook `ns-golden-prelabels.ipynb` |
| B (tracking) | 6 windows of 10 s at 5 fps (300 frames), person and bag tracks, MOTChallenge format | `labels/golden_B/` (answer key: `ground_truth/`) | `perception/labeling/golden_tracking.py`, `golden_tracking_truth.py`; notebook `ns-golden-tracking.ipynb` |

Golden C (actions and events) belongs to Team 2.

How A and B were built:

1. **Sampling.** Frames and windows are drawn at random, stratified by site, from the held-out test
   clips (`data/splits/detector_test.txt`), with a fixed seed (`configs/labeling/golden_sample.yaml`).
   Why: [decision 0008](../../docs/decisions/0008-golden-test-set-sampling.md).
2. **Drafts.** SAM 3 drafts the boxes (plus ByteTrack draft IDs for B), exported for CVAT.
3. **Correction.** One labeler (Nour) corrects every frame in CVAT and logs the active minutes.
   Golden A's first 10 frames were labeled from scratch, as a timing baseline. Rules:
   [detection guide](../../docs/labeling/golden_detection_guide.md),
   [tracking guide](../../docs/labeling/golden_tracking_guide.md).
4. **Answer key.** Code rebuilds the ground truth from the untouched CVAT exports and prints its
   SHA-256, which must match the checksum in data/README.md.

Golden A is scored twice: on the **clean** pictures, and on **damaged** ones (the same frames with
Ward's synthetic bad-camera effects, `perception/detector/damage.py`). Scoring settings:
[`configs/detector/golden_A_scoring.yaml`](../../configs/detector/golden_A_scoring.yaml).

## The al-v1 experiment

**Design.** Strategies `random`, `least_confident` and `disagreement` (SAM 3 vs RF-DETR) each pick
20 frames per round for 3 rounds, at most one frame per clip. The **control** trains on random's frames
with raw SAM 3 labels (no human correction). Every model starts from plain COCO RF-DETR Medium with a
frozen encoder for 10 epochs and is trained with 3 seeds. Seed 0's model picks the next round's frames.
Test: golden A only (clean = primary, damaged = secondary).

### Configs

| File | What it fixes |
|---|---|
| [`configs/active_learning/al_v1.yaml`](../../configs/active_learning/al_v1.yaml) | classes, pool, strategies, rounds, frames per round, seeds, recipe-trial settings |
| [`configs/active_learning/recipe_v1.yaml`](../../configs/active_learning/recipe_v1.yaml) | how every model is trained (RF-DETR options, epochs, learning rate) |
| [`configs/active_learning/analysis_v1.yaml`](../../configs/active_learning/analysis_v1.yaml) | primary comparison, bootstrap (2,000 paired resamples, seed 0, 95%), sanity tolerance |
| [`configs/detector/golden_A_scoring.yaml`](../../configs/detector/golden_A_scoring.yaml) | golden A's folder, split and class renames |

Changing anything that affects picks or training means a new `name` in `al_v1.yaml`, so runs never mix.

### Running it

Colab, **T4 GPU**, with a classic `GH_TOKEN` (`repo` scope) in Secrets. Run section **(a) Setup**
first in every session, then one other section:

| Order | Notebook section | What it does | Writes to `runs/al-v1/` |
|---|---|---|---|
| 1 | (b) x = 0 | scores plain COCO RF-DETR Medium on golden A | `x0-coco/` |
| 2 | (c) Recipe trial | 20 random pool frames with raw SAM 3 labels, frozen vs unfrozen encoder; SAM 3-valid mAP per epoch (never golden A). Put the winner in `al_v1.yaml` (`training.freeze_encoder`, `training.epochs`) | `trial/` |
| 3 | (d) Round k: select, K = 1 | freezes the pool (round 1); each strategy picks 20 frames; CVAT jobs | `pool/`, `round_1/` |
| 4 | correct in CVAT | import `prelabels_coco.json`, correct, export COCO 1.0 as `corrected_coco.json`; minutes in `timing_log.csv` (steps in the notebook, after cell 7) | `round_1/cvat/` |
| 5 | (e) Round k: train, K = 1 | trains every strategy + control x 3 seeds from COCO; scores each on golden A | `round_1/<strategy>/seed_<s>/` |
| 6 | repeat 3-5 for K = 2, 3 | | `round_2/`, `round_3/` |
| 7 | (f) Analysis, cells 9-11 | re-predicts golden A with plain COCO + the 12 seed-0 models, checks they reproduce the saved scores, then tables, bootstrap and figures | `analysis/` |

Every section is resumable after a Colab disconnect: run (a) again, then the same section.

### Drive paths

Inputs (under `faceblind-va/data/`):

- `labels/sam3_pseudo_v4/`: Ward's SAM 3 labels (one `<clip>.tar` per clip + `config.json`). The pool
  is its train clips; its valid clips monitor training. SAM 3 is not rerun.
- `labels/golden_A/ground_truth/`: the test set.

Outputs (under `faceblind-va/runs/al-v1/`):

```
x0-coco/                  plain COCO on golden A
trial/                    recipe trial: curves.png, curves.csv, run.json
pool/pool.json            the frozen pool
round_<k>/                picks.csv, run.json, corrections.json, labeling_time.csv/json
  cvat/<job>/             prelabels_coco.json (SAM 3 drafts), corrected_coco.json (human)
  cvat/timing_log.csv     active labeling minutes
  <strategy>/seed_<s>/    run.json, scores.json, metrics.csv, last_ema.pth (seed 0 only)
analysis/                 the results (below)
```

### Results

All in `faceblind-va/runs/al-v1/analysis/`:

| File | Content |
|---|---|
| `results.csv` | one row per run: golden A scores, clean and damaged |
| `seeds_summary.csv` | mean and range over the 3 seeds, per strategy and budget |
| `bootstrap.csv` | paired bootstrap for every comparison; the 3 primary rows first (`role` = primary) |
| `labeling_cost.csv` | human minutes per strategy and round, cumulative |
| `picks_frames.csv`, `picks_summary.csv` | what each strategy picked, and how its SAM 3 drafts were edited |
| `sanity.csv` | re-predicted seed-0 scores next to each `run.json` |
| `figures/*.png` | mAP vs frames (clean, damaged), mAP vs labeling minutes, per-class AP |
| `analysis.json` | commit, configs, bootstrap settings, golden A hash; repeats the primary rows |
| `detections/` | golden A boxes per picture for each re-predicted model |

**Primary comparison** (fixed before looking at the results): each strategy and the control minus
random, at 60 frames, on clean pictures. A difference counts as convincing only if it has the same sign
in all 3 seeds **and** its seed-0 bootstrap interval excludes 0.

## Code map

| Module | Role |
|---|---|
| `pool.py`, `archive.py` | the pool; reading Ward's SAM 3 archives (copied from Drive to local disk) |
| `labels.py` | SAM 3's classes to the 4 AL classes; COCO files to boxes per frame |
| `predict.py`, `strategies.py`, `select.py` | RF-DETR on the pool, a score per strategy, the picks |
| `cvat.py`, `timelog.py` | CVAT jobs and corrections; labeling minutes |
| `trial.py`, `checks.py` | recipe trial; GPU check and epoch-0 start check |
| `rounds.py` | `select_round` (section d), `train_round` (section e) |
| `score_golden.py`, `golden_dets.py` | golden A scores; per-picture boxes for the analysis |
| `analysis.py`, `figures.py` | section (f): tables, bootstrap, figures |

Tests: `tests/test_al_*.py` (CPU, synthetic data).
