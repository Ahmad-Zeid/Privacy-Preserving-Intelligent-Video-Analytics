# P2: appearance (RGB) action recognition on MEVA

Team 2, P2. Numbers here come only from executed runs; pending work is marked as such.

## Question
How well can an RGB video model recognise the 8 MEVA actions when **heads are blurred** the way
Team 1 blurs them at deployment, and how much accuracy does the blur cost? This is the RGB side of
the keypoint (P1, ST-GCN) vs RGB comparison, and its per-class probabilities feed late fusion.

## Data
- **Split v2** (`data/splits/`, `make_split.py`, commit df71769): 32,903 action windows, 8 classes,
  single-label, grouped by date + start hour (one moment seen by several cameras never sits in two
  splits), about 70/15/15 per class. All 101 golden clips (decision 0008) are in test. v2 fixes the
  actor of 6,616 object-action windows (v1 took MEVA's first-listed actor, often the object); windows,
  labels and split membership are unchanged.
- **Manifest** `meva_windows_v1.1` (`build_manifest.py` on split v2): 32,902 windows (1 test window
  skipped, too few person boxes). It was built before d2f97af, so it still holds the 2 train rows whose
  activity lists no person (2 of 22,319 train windows; val and test unaffected).
- **Clips** (`data/scripts/extract_clips.py`): for every manifest window, a 224×224 clip of the person
  (box + 20% padding, the same crop as `clip_loader.py`), 10 fps. It runs in the cloud: each video is
  downloaded, cut into clips and deleted, so only the clips are kept. All 32,902 extracted and checked
  (none missing): 22,319 train, 5,120 val, 5,463 test.

## Setup (`behavior/actions/mvit_train.py`)
- **Model:** MViTv2-S, Kinetics-400 pretrained (torchvision), new 8-class head, fine-tuned.
- **Window:** P1's window, 32 points at 10 fps (3.1 s): random inside the clip in training,
  centred in evaluation; every 2nd point is kept, so 16 frames.
- **Head blur (`--blur team1`):** Team 1's own `blur_region` / `blur_crop_head`
  (`perception/privacy/head_blur.py`) with `configs/perception.yaml` settings (pixelate to 4×4,
  Gaussian σ 6) over the top of the person: the pipeline's fallback (top 30% of the person box),
  i.e. the top 36% of the padded clip. It over-blurs, never under-blurs. Val is blurred the same way.
- **Training:** AdamW (lr 1e-4, weight decay 0.05), cosine schedule, batch 8, mixed precision,
  class-weighted cross-entropy (inverse frequency, train only), seed 0, all 22,319 train clips. The
  checkpoint is the epoch with the best val macro-F1.
- **Classes:** same order as P1's `stgcn_pose.yaml`, so probabilities line up for fusion.
- Hardware: Kaggle, T4, about 65 min per epoch.

## Results (validation, 5,120 windows)
| Run | Blur | Epochs | Val macro-F1 | Val acc |
|---|---|---|---|---|
| Qwen3-VL-4B zero-shot (baseline)† | Team 1 | – | 0.264 | 0.273 |
| MViTv2-S | none | 4 | 0.863 | 0.890 |
| MViTv2-S | Team 1 | 4 | 0.837 | 0.867 |
| **MViTv2-S (final model)** | **Team 1** | **8** | **0.840** | **0.871** |

† Balanced sample of val (50 windows per class, 400; `qwen_actions.py`, seed 0), not the full
val; no training. 8 frames of the same centred window, head-blurred; the class probabilities are
the model's scores for the 8 answer letters. Test, same kind of sample: macro-F1 0.260, acc 0.275.
Chance is 0.125. An earlier run on a 6-class version of the split (148 val windows) gave 0.26.

Val macro-F1 per epoch:
- no blur, 4 epochs: 0.797, 0.831, 0.853, 0.863
- blur, 4 epochs: 0.764, 0.803, 0.821, 0.837
- blur, 8 epochs: 0.762, 0.783, 0.801, 0.834, 0.821, 0.829, 0.836, 0.840 (train loss 0.93 → 0.045)

Training twice as long gains only 0.003 (0.837 → 0.840) while the train loss falls to 0.045: the
model has plateaued and fits the training clips almost perfectly. The 8-epoch model is the final one
because it is best on val.

### Cost of the head blur
Same model, same data, same settings and epochs (4), only the blur differs:
**0.863 − 0.837 = 0.026 val macro-F1** (accuracy 0.890 → 0.867). The gap is 0.026–0.033 at every
epoch, so it is a steady difference rather than noise; one seed each. The blurred model keeps about
97% of the unblurred score (0.837 / 0.863). A likely reason for the gap: head direction helps tell
enter from exit and the direction of an action, and the blur removes it.

### Training-data size (blurred, 4 epochs, val)
Same settings, only the share of train used (random sample, seed 0, `--train-fraction`):

| Train share | Train clips | Val macro-F1 per epoch | Best val macro-F1 | Val acc |
|---|---|---|---|---|
| 35% | 7,811 | 0.577, 0.704, 0.760, 0.800 | 0.800 | 0.830 |
| 100% | 22,319 | 0.764, 0.803, 0.821, 0.837 | 0.837 | 0.867 |

With about a third of the data the model loses 0.037 macro-F1, and it is still rising at epoch 4,
so more data still helps but with diminishing returns. One seed each.

### Per class (final model: blurred, 8 epochs, val)
| Class | n | Precision | Recall | F1 |
|---|---|---|---|---|
| pick_up | 828 | 0.78 | 0.87 | 0.82 |
| put_down | 781 | 0.82 | 0.78 | 0.80 |
| carry | 409 | 0.79 | 0.69 | 0.74 |
| transfer | 180 | 0.64 | 0.64 | 0.64 |
| enter | 1,046 | 0.94 | 0.95 | 0.94 |
| exit | 1,030 | 0.94 | 0.95 | 0.94 |
| sit_down | 428 | 0.93 | 0.90 | 0.92 |
| stand_up | 418 | 0.92 | 0.89 | 0.90 |

Top confusions (true → predicted): put_down → pick_up 81, carry → pick_up 52, pick_up → put_down 50,
exit → enter 46, enter → exit 44, put_down → carry 39.

### What the errors say
- **Body actions are easy** (enter/exit 0.94, sit_down/stand_up 0.90–0.92).
- **Object actions are harder.** transfer is the weakest (0.64): the smallest class (815 train
  clips), it involves two people, and a v2 transfer window follows either participant (MEVA does not
  say who gives and who receives). carry is still missed most among the larger classes (recall 0.69),
  mostly as pick_up, since carrying usually happens right before or after a pick-up.
- **Time direction** remains the main error (put_down ↔ pick_up, enter ↔ exit): the same motion in
  opposite directions.

## Results (test, 5,463 windows, scored once)
Final model (blurred, 8 epochs, chosen on val), scored once on the full test split including the
golden clips (decision 0010): **macro-F1 0.853, accuracy 0.873** (val: 0.840 / 0.871).

| Class | pick_up | put_down | carry | transfer | enter | exit | sit_down | stand_up |
|---|---|---|---|---|---|---|---|---|
| Test F1 | 0.82 | 0.79 | 0.80 | 0.70 | 0.94 | 0.93 | 0.93 | 0.91 |

Top confusions (true → predicted): put_down → pick_up 102, pick_up → put_down 82, enter → exit 60,
exit → enter 53, carry → pick_up 36, carry → put_down 32. Same pattern as val: time direction is
the main error, transfer the weakest class.

## Earlier runs (superseded)
The first runs used split v1, where 6,616 object-action windows were centred on the object instead of
the person, and only 35% of train: 0.772 (blur) and 0.816 (no blur) val macro-F1, carry recall 0.44.
They were replaced after the v2 fix; with the person-centred clips carry recall is 0.69.

## Limitations
- In-domain only: all splits share MEVA's site, cameras and actors, and 4 of 6 test hours border a
  training hour (decision 0008), so scores may be somewhat optimistic.
- The blur is Team 1's crop-level fallback, which blurs more than the pose-based head box used at
  deployment; it covers the same pixels or more.
- No background class: every window is forced into one of the 8 classes.
- One seed per run.
- Test was scored once (decision 0010), after the model was chosen on val only; test is slightly
  above val, within what the adjacent test hours above could explain.

Code: `behavior/actions/mvit_train.py` as committed on `mariam/mvit-actions` (git blob 7c0947d); the
runs used the same code before it was reformatted for the line-length check (identical syntax tree).
Run outputs (not in git): Drive folder `p2-rgb-actions-mariam` (`best.pt`, `val_probs.npz`,
`metrics.json`, `history.csv`, `MODEL_CARD.txt`, `test_metrics.json`, `test_probs.npz`); the 35% run
`mvit-blur-v11-35pct-4ep-s0` (`metrics.json`, `history.csv`); Qwen3-VL `qwen3vl-v2-bal50`
(`{val,test}_probs.npz`, `{val,test}_predictions.csv`, `{val,test}_metrics.json`).

## Reproduce
```
python data/scripts/extract_clips.py meva_windows_v1.1.jsonl.gz --out CLIPS --split train
python behavior/actions/mvit_train.py --clips CLIPS --out RUN --blur team1 --epochs 8
python behavior/actions/mvit_train.py --clips CLIPS --out RUN --eval-test
```
Outputs per run: `best.pt`, `last.pt`, `history.csv`, `metrics.json`, `val_probs.npz` (and
`test_metrics.json`, `test_probs.npz` after `--eval-test`).

## Runtime scores for fusion
`behavior/actions/rgb_scores.py` scores each person track in Team 1's `tracks.jsonl` on the
head-blurred video, on the same time grid as P1's `predict.score_tracks` (1 s stride, t = window
end), and writes the JSONL read by `behavior.actions.fusion`. Not yet run: waiting for Team 1's
tracks and blurred videos for the golden clips.

## Next
Late fusion with P1 (`test_probs.npz` is shared); runtime scores on the golden clips.
