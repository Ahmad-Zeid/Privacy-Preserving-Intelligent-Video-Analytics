# P1: four-class RF-DETR Medium results

**Bottom line.** RF-DETR Medium fine-tuned on SAM 3 pseudo-labels (no human training labels) beats the
original COCO detector on golden A, the hand-labeled test set: mean AP 0.437 → 0.521
(+0.085, 95% range +0.034 to +0.131) on clean frames and +0.097 (+0.043 to +0.154) on damaged
frames. That meets goal G1 ("range of the gain above 0"). Same model size and speed as before.
Status (Dec 11): **not deployed yet**; the server and `configs/perception.yaml` still use the
original COCO weights.

Recorded from the completed notebook saved on December 8, 2026. Run directory:
`faceblind-va/runs/rfdetr-m-pipeline-final-v1-s0/` on the private Drive.
The notebook records initial code snapshot `4da9f7e` and preparation repair `fb3164b`.
These runtime snapshots preceded the publication commit containing this summary.

## Use the fine-tuned detector (for P2, P3, P4 and Team 2 re-scoring)

1. **Get the file.** `checkpoint_best_total.pth` (about 130 MB) is in Ward's Drive, run folder
   `faceblind-va/runs/rfdetr-m-pipeline-final-v1-s0/`. Ask Ward to share it with you (Viewer), then in
   Google Drive: Shared with me → right-click the file → Organize → Add shortcut → somewhere in your
   My Drive (e.g. `faceblind-va/`). Never commit it to git.
2. **Point the pipeline at it**, one of:
   - `configs/perception.yaml` → `detector.weights: /content/drive/MyDrive/faceblind-va/checkpoint_best_total.pth`
     (your local copy of the config; don't commit a personal path), or
   - the environment variable `FACEBLIND_DETECTOR_WEIGHTS=<path>`, no config edit (the AWS server uses this).
3. **Nothing else changes.** It detects the same 4 classes the pipeline keeps (person, backpack, handbag,
   suitcase), loads with `RFDETRMedium.from_checkpoint` in `perception/detector/rfdetr_detector.py`, and
   restores its own 704 px input size from the checkpoint. If RF-DETR warns that the checkpoint has no
   `model_config`, pass `resolution=704`.
4. **Report which detector you used**: "COCO RF-DETR-M" vs "fine-tuned RF-DETR-M (run
   rfdetr-m-pipeline-final-v1-s0)", so numbers stay comparable. Expect more people and bags found:
   golden A AP50 person 0.83 → 0.92, backpack 0.48 → 0.68 (tables below).

## Setup and completion

- Four detector classes: person, backpack, handbag and suitcase.
- Selected MEVA split: 324 training, 149 validation and 111 test videos (584 total).
- Training view: 19,662 images; validation view: 2,316 images.
- Cached SAM 3 pseudo-labels are reused; briefcase and shopping bag map to handbag.
- RF-DETR Medium at 704px; configuration: `configs/detector/rfdetr_m_pipeline_final.yaml`.
- Training stopped after 16 epochs through early stopping. The checkpoint log reports
  best EMA validation AP of 0.5406. The wrapper printed 0.5513 from its merged metric
  history; use the checkpoint value when describing the selected training checkpoint.
- Both the original COCO detector and fine-tuned detector were evaluated at 704px.
- A focused learning-rate search is implemented, but the saved search cells contain
  no completed search results. The results below belong to the baseline fine-tune.

## Test AP (IoU 0.50:0.95)

Numbers below are rounded saved notebook outputs. Each pair is original → fine-tuned.
SAM 3 test labels measure agreement with the teacher. Golden A is the separate
human-labeled evaluation; do not conflate the two.

| Class | SAM 3 test, clean | SAM 3 test, damaged | Golden A, clean | Golden A, damaged |
|---|---|---|---|---|
| Person | 0.561 → 0.686 | 0.519 → 0.631 | 0.532 → 0.642 | 0.481 → 0.588 |
| Backpack | 0.316 → 0.543 | 0.226 → 0.423 | 0.329 → 0.504 | 0.272 → 0.428 |
| Handbag | 0.324 → 0.408 | 0.240 → 0.327 | 0.343 → 0.387 | 0.272 → 0.301 |
| Suitcase | 0.481 → 0.693 | 0.419 → 0.610 | 0.542 → 0.551 | 0.441 → 0.536 |

| Evaluation | Mean AP gain | Reported 95% interval |
|---|---|---|
| SAM 3 test, clean | +0.162 | +0.111 to +0.221 |
| SAM 3 test, damaged | +0.146 | +0.099 to +0.194 |
| Golden A, clean | +0.085 | +0.034 to +0.131 |
| Golden A, damaged | +0.097 | +0.043 to +0.154 |

The Golden A improvement is 8.5 AP percentage points on clean images and 9.7 points
on damaged images. All four class point estimates improve, though the clean suitcase
AP change is small. Overall intervals do not establish per-class significance.

## Golden A AP50

| Class | Clean, original → fine-tuned | Damaged, original → fine-tuned |
|---|---|---|
| Person | 0.83 → 0.92 | 0.78 → 0.88 |
| Backpack | 0.48 → 0.68 | 0.40 → 0.64 |
| Handbag | 0.51 → 0.57 | 0.43 → 0.49 |
| Suitcase | 0.68 → 0.75 | 0.61 → 0.73 |

## A bug that invalidated the earlier small tests

Before this run, a dozen small fine-tunes (20 videos each, Dec 6-7) all made bags, bottles and books
worse than the original. That conclusion was wrong. RF-DETR 1.12 numbers a custom dataset's classes
from **0** (person = 0, backpack = 1, ...), but `coco_start.py` copied the COCO rows into slots
numbered from **1**, so every class started from the wrong COCO row (person from an empty row,
backpack from person, ...). The preparation check caught it: before training, person AP was 0.00 with
the old indexing and 0.60 (same as the original model) with the fix. `coco_start.py` now writes
zero-based slots, and `final_run.py` refuses to train if the remapped model scores below the original
before training. The old small-test results were dropped for that reason; only the numbers on this
page are valid.

## Next steps

1. Deploy: download `checkpoint_best_total.pth` from the run folder, `serving/deploy/aws.sh weights
   <file>`, and set `detector.weights` for local runs. Then re-measure server speed (704 px input).
2. Re-score with the new detector: missed-head rate on golden A (P3) and tracking on golden B (P4).
3. Optional, if GPU time allows: higher input resolution for small bags (median bag is 13-15 px at
   model size), the prepared learning-rate search (`configs/detector/pipeline_lr_search.yaml`), more seeds.

## Artifacts and limits

The saved notebook reads `scores_test.json` and `scores_golden_A.json` from the run
folder. Keep those files, `run.json`, audit/initialization records, W&B logs and model
checkpoints on Drive. This summary transcribes existing results; publishing it did
not rerun training or evaluation. Model weights, footage, labels and raw notebook
outputs are excluded from Git under the repository rules. Detection results alone
do not establish tracking, event-detection or end-to-end deployment performance. All test
videos come from MEVA's three sites; transfer to new cameras (e.g. Airbus footage) is untested.
