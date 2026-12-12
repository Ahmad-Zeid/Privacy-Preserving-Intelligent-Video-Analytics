# Team 2 ownership models: results (P3)

**Status: draft, 2026-12-12.** Numbers are final for this commit; the text may still change.
Owner: @Tia-Charaf.

Question: given face-blind tracks only (boxes, no faces, no appearance), who owns each object, and in
what state is it (with owner, unattended, abandoned)? Output: `ownership.jsonl`
(`contracts/schemas.py::OwnershipFrame`), read by the event engine.

## 1. Setup

**Models** (`behavior/ownership/`), all online (frame by frame, no look-ahead):

| Model | What it is | Weights |
|---|---|---|
| Nearest person | Owner = the closest person | none |
| Rules (baseline) | Evidence score from contact, co-motion and distance (`rules.py`, `configs/ownership/rules.yaml`) | none |
| Logistic regression, gradient boosting | Per pair, 44 hand-made history features (`classic.py`) | scikit-learn |
| MLP | Per pair, per frame | 1,537 |
| GRU, LSTM | Per pair, memory over time | 4,545 / 6,049 |
| Pair transformer | GRU memory per pair + attention across all people near the object + a "no owner" token | 22,785 |

- Inputs: 13 per person–object pair per frame (7 shared with the rules + 6 learned-only: vertical
  foot offset, contact depth, approach speed, who brought the object). Memory is frozen while a person
  is out of view. The state (with owner / unattended / abandoned) comes from the rules' state code with
  the thresholds of `configs/indicators.yaml`, so all models share it.
- Training (`train.py`, `configs/ownership/learned.yaml`): 15,629 episodes, half from 1,000 realistic
  synthetic scenes (seed 0; detector misses and track breaks included) and half from MEVA train
  activities (label = the activity's people, from the middle of the activity on). Binary
  cross-entropy per pair (softmax over people + "no owner" for the transformer); AdamW, lr 0.002,
  cosine schedule, 15 epochs, epoch kept by validation loss. Seed 0, one run per model.
- MEVA pairs (`meva_pairs.py`): MEVA ground-truth boxes turned into `tracks.jsonl`; the person and the
  object of each activity found by type, never by position (MEVA lists the object first in about half
  of the activities). Split: `data/splits/` v2 (by date and hour).

**Metrics** (`evaluation/team2/ownership_eval.py`, `ownership_metrics.py`):

- *MEVA owner agreement* (val, 2,138 activities): at the end of each pick up / put down / carry /
  transfer, is the predicted owner one of the activity's people? MEVA does not say who owns what,
  so this is agreement, not accuracy. Chance (pick at random among the people near the object): 11.1%.
- *Synthetic owner / state accuracy*: true owner per frame, prediction paired within 0.5 s. "Detected
  frames" = frames where the detector simulation kept the object (it misses 75% of bags, so the
  strict number counts mostly missed frames).
- *Time to correct owner*: from the moment an object gets an owner, how long until the prediction is
  right and stays right (median, and the share of cases where it gets there).
- Threshold: the owner threshold `min_prob` was swept 0.1–0.8 on validation; criterion = mean of MEVA
  agreement and synthetic detected-frame owner accuracy (`configs/ownership/eval.yaml`). 0.1 won for
  every learned model.

## 2. Validation (MEVA val + synthetic val, seed 1, 200 scenes)

| Model | MEVA agreement | Synthetic owner, detected | Synthetic state, detected | Time to correct owner (median / found) |
|---|---|---|---|---|
| **Pair transformer** | **66.0%** | **79.3%** | 67.0% | 0.5 s / 76% |
| Gradient boosting | 62.4% | 76.6% | 64.8% | 0.6 s / 74% |
| GRU | 61.2% | 77.3% | 67.6% | 0.5 s / 75% |
| Logistic regression | 59.8% | 71.4% | 62.2% | 0.6 s / 68% |
| LSTM | 59.4% | 76.6% | **68.2%** | 0.5 s / 74% |
| MLP | 51.6% | 72.5% | 63.5% | 1.1 s / 72% |
| Rules (baseline) | 54.3% | 61.6% | 57.2% | 2.0 s / 61% |
| Nearest person | 46.9% | 39.4% | 30.5% | 0.2 s / 36% |
| Chance | 11.1% | | | |

Commits: rules and nearest `ada4c5d`; MLP, GRU, LSTM, logistic regression, gradient boosting trained
at `fdd1b62`, evaluated at `9d40293`; transformer trained and evaluated at `56fe897` (all on `main`).

## 3. Test (synthetic test, seed 2, 200 scenes; scored once)

| Model | Synthetic owner, detected | Synthetic state, detected | Time to correct owner |
|---|---|---|---|
| **Pair transformer** | **81.3%** | 70.4% | 0.5 s / 78% |
| GRU | 80.0% | 69.4% | 0.5 s / 77% |
| LSTM | 79.9% | **70.1%** | 0.5 s / 77% |
| Gradient boosting | 79.0% | 66.7% | 0.6 s / 77% |
| MLP | 74.5% | 65.3% | 0.8 s / 73% |
| Logistic regression | 73.9% | 63.5% | 0.6 s / 70% |
| Rules | 63.7% | 58.9% | 2.1 s / 63% |
| Nearest person | 44.0% | 31.8% | 0.1 s / 39% |

Thresholds from validation (0.1 for learned models); test scored at `9d40293` (transformer
`56fe897`). MEVA test owner agreement is not scored yet (MEVA test pairs not built; `meva_pairs.py`
refuses the test split without `--final-eval`).

## 4. Fine-tuning (validation only, `bf453ac`)

Eight variations of the transformer (learning rate 1e-3 to 3e-2, hidden size 64, MEVA share 0.3 / 0.7,
without the 6 extra inputs): none beat the default (all within 0.8 points on MEVA agreement);
lr 3e-2 diverges (8.6%). Without the extra inputs: 65.2% vs 66.0%. The default is kept.

## 5. Events from the ownership models (MEVA val, handoffs)

The event engine (`behavior/events/`) raises a handoff when the owner and another person touch the
object together and then the ownership model moves the owner to that person. Scored against the 96
MEVA val transfer activities (265 clips, ground-truth tracks), `evaluation/team2/score.py`, ±2 s on
the start time. Validation only.

| Ownership | Handoffs raised | Precision | Recall | F1 |
|---|---|---|---|---|
| Rules | 46 | 58.7% | 28.1% | 0.38 |
| Transformer, threshold 0.1 | 675 | 12.1% | 85.4% | 0.21 |
| Transformer, threshold 0.3 | 575 | 14.1% | 84.4% | 0.24 |
| Transformer, threshold 0.5 | 64 | 43.8% | 29.2% | 0.35 |

The transformer finds most real transfers but switches owners far too often, and the engine reads
each switch during contact as a handoff (666 of 675 handoffs at 0.1 were confirmed by an ownership
switch). Better ownership at the end of an activity does not by itself give better events.

## 6. Switch hold and the pipeline setting

`inference.switch_hold_s` (`behavior/ownership/learned.py`, `configs/ownership/learned.yaml`): a new
top person replaces the earlier owner only after staying on top that long; until then the earlier
owner is kept. Inference only, no retraining; 0 = the old behaviour (a test checks this). Swept on
validation only (same data as sections 2 and 5), transformer checkpoint of section 2:

| Hold | Threshold | Handoffs raised | Precision | Recall | Handoff F1 | MEVA agreement | Synthetic owner, detected | Time to correct owner |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.1 | 675 | 12.2% | 85.4% | 0.21 | **66.0%** | **79.3%** | 0.5 s / 76% |
| 0 | 0.3 | 575 | 14.1% | 84.4% | 0.24 | 65.7% | 79.1% | 0.5 s / 76% |
| 0 | 0.5 | 64 | 43.8% | 29.2% | 0.35 | 56.1% | 78.1% | 0.6 s / 75% |
| 0.5 s | 0.1 | 250 | 29.2% | 76.0% | 0.42 | 58.5% | 78.3% | 0.75 s / 76% |
| **0.5 s** | **0.3** | 203 | 32.0% | 67.7% | **0.43** | 58.6% | 78.5% | 0.6 s / 76% |
| 0.5 s | 0.5 | 32 | 65.6% | 21.9% | 0.33 | 54.1% | 77.5% | 0.6 s / 76% |
| 1 s | 0.1 | 164 | 34.2% | 58.3% | 0.43 | 56.6% | 77.7% | 1.0 s / 76% |
| 1 s | 0.3 | 129 | 34.9% | 46.9% | 0.40 | 56.7% | 78.1% | 0.65 s / 76% |
| 1 s | 0.5 | 21 | 66.7% | 14.6% | 0.24 | 53.4% | 77.2% | 0.6 s / 76% |
| 2 s | 0.1 | 116 | 35.3% | 42.7% | 0.39 | 54.4% | 76.8% | 1.1 s / 75% |
| 2 s | 0.3 | 96 | 38.5% | 38.5% | 0.39 | 54.4% | 77.4% | 0.6 s / 76% |
| 2 s | 0.5 | 18 | 77.8% | 14.6% | 0.25 | 52.6% | 76.6% | 0.6 s / 76% |
| 3 s | 0.1 | 102 | 38.2% | 40.6% | 0.39 | 53.6% | 75.6% | 1.0 s / 75% |
| 3 s | 0.3 | 86 | 43.0% | 38.5% | 0.41 | 53.6% | 76.6% | 0.6 s / 75% |
| 3 s | 0.5 | 16 | 81.2% | 13.5% | 0.23 | 52.2% | 76.0% | 0.6 s / 75% |
| Rules | | 46 | 58.7% | 28.1% | 0.38 | 54.3% | 61.6% | 2.0 s / 61% |

**Pipeline setting: hold 0.5 s, threshold 0.3** (`configs/ownership/pipeline.yaml`). It is the only
setting that beats the rules on all of handoff F1, MEVA agreement, synthetic owner accuracy and time
to correct owner. Longer holds lower recall without raising F1; threshold 0.5 raises almost no
handoffs. `python -m behavior.run` and the end-to-end pipeline use it by default, and fall back to
the rules (with a warning) when the checkpoint or torch is missing.

Two operating points, reported apart:
- *Ownership model* (sections 2 and 3): no hold, threshold 0.1, 66.0% MEVA agreement.
- *Pipeline* (events): hold 0.5 s, threshold 0.3, 58.6% MEVA agreement, handoff F1 0.43 vs 0.38 for
  the rules. The hold costs agreement because MEVA activities are short (median 2.7 s for
  transfers): when the right person takes the lead late, the hold has not let them through yet.

The gain over the rules on handoffs is modest: 96 true events, one seed, and the setting was chosen
among 15 on the same validation data, so 0.43 is optimistic. Fair summary: at least as good as the
rules on handoffs, clearly better on ownership.

## 7. Files (not in git)

Weights and results are never in git. Copies are on the private team Drive under
`faceblind-va/runs/ownership/`, in the same layout as `outputs/` in the repo:

| Drive folder | Files | What |
|---|---|---|
| `ownership_models/transformer-s0/` | `model.pt`, `run.json` | **Pipeline model** (`configs/ownership/pipeline.yaml`) |
| `ownership_models/{gru,lstm,mlp}-s0/` | `model.pt`, `run.json` | Section 2 and 3 models |
| `ownership_models/{logreg,gbm}-s0/` | `model.joblib`, `run.json` | Section 2 and 3 models |
| `ownership_eval/` | `*_val.json`, `*_test.json` | Sections 2 and 3 (each file records its commit) |
| `ownership_eval/` | `ft-*_val.json` | Section 4 |
| `ownership_eval/` | `handoffs_meva_val.json`, `switch_hold_sweep_val.json`, `scripts/` | Sections 5 and 6, and the scripts that made them |

`run.json` records the training commit, config, data and epoch. To use the pipeline model, put
`model.pt` at `outputs/ownership_models/transformer-s0/model.pt` (or set an absolute path in
`configs/ownership/pipeline.yaml`); without it the pipeline warns and uses the rules. Check the copy:
SHA-256 of the pipeline `model.pt` = `cc3e8fd14c22ebc73c542bf8af77c665ebbf795416e64c52a995da4989a16dd3`.

## 8. Limitations

- One seed per model, no confidence intervals; differences of a point or two are within noise.
- MEVA agreement is not accuracy: MEVA does not label owners, and boxes objects only during an
  activity (median 0.7 s), so long-term ownership and the abandoned / unattended states cannot be
  checked on MEVA.
- Synthetic scenes are made up; the detector simulation uses the old detector's bag miss rate (75%).
- All results are on ground-truth tracks. Not yet run on Team 1's tracks.
- Handoffs only (section 5): no real-footage score for abandoned / unattended. Needs event labels on
  the golden event clips G330 / G331 (decision 0008, part C).
- W&B: check that every run above is logged (project `faceblind-va`).
