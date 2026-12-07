# P2: appearance (RGB) action recognition on MEVA

Team 2, P2. Numbers here come only from executed runs; pending runs are marked as such.

## Question
How well can an RGB video model recognise the 8 MEVA actions when **heads are blurred** the way
Team 1 blurs them at deployment, and how much accuracy does the blur cost? This is the RGB side of
the keypoint (P1, ST-GCN) vs RGB comparison, and its per-class probabilities feed late fusion.

## Data
- **Split v1** (`data/splits/`, `make_split.py`): 32,903 action windows, 8 classes, single-label,
  grouped by date + start hour (one moment seen by several cameras never sits in two splits),
  about 70/15/15 per class. All 101 golden clips (decision 0008) are in test.
- **Clips** (`data/scripts/extract_clips.py`): for every manifest window, a 224×224 clip of the
  person (box + 20% padding, the same crop as `clip_loader.py`), 10 fps. It runs in the cloud: each
  video is downloaded, cut into clips and deleted, so only the clips are kept (~0.12 MB per window).
- Status: train and val fully extracted (22,319 / 5,120 clips); test in progress.

## Setup (`behavior/actions/mvit_train.py`)
- **Model:** MViTv2-S, Kinetics-400 pretrained (torchvision), new 8-class head, fine-tuned.
- **Window:** P1's window, 32 points at 10 fps (3.1 s): random inside the clip in training,
  centred in evaluation; every 2nd point is kept, so 16 frames.
- **Head blur (`--blur team1`):** Team 1's own `blur_region` / `blur_crop_head`
  (`perception/privacy/head_blur.py`) with `configs/perception.yaml` settings (pixelate to 4×4,
  Gaussian σ 6) over the top of the person: the pipeline's fallback (top 30% of the person box),
  i.e. the top 36% of the padded clip. It over-blurs, never under-blurs. Val/test are blurred the
  same way.
- **Training:** AdamW (lr 1e-4, weight decay 0.05), cosine schedule, batch 8, mixed precision,
  class-weighted cross-entropy (inverse frequency, train only), seed 0. The checkpoint is the epoch
  with the best val macro-F1. Test is scored once, at the end (`--eval-test`).
- **Classes:** same order as P1's `stgcn_pose.yaml`, so probabilities line up for fusion.
- Hardware: Kaggle, 1× T4, about 25 min per epoch on 7.7k clips.

## Results (validation)
| Run | Train data | Blur | Epochs | Val macro-F1 | Val acc |
|---|---|---|---|---|---|
| Qwen3-VL-4B zero-shot (baseline) | none | no | – | 0.26* | – |
| **MViTv2-S** | 35% (7,722 clips) | Team 1 | 6 | **0.772** | **0.813** |
| MViTv2-S | 35% (same clips) | none | 6 | 0.816 | 0.851 |
| MViTv2-S | 100% (22,319 clips) | Team 1 | 5 | pending | pending |

\* Earlier 6-class version of the split, 148 val windows; not directly comparable.

Training curves (val macro-F1 per epoch, 35% of train):
- blurred: 0.513, 0.709, 0.741, 0.749, 0.768, 0.772 (train loss 1.30 → 0.21)
- unblurred: 0.612, 0.738, 0.789, 0.799, 0.813, 0.816 (train loss 1.23 → 0.17)

Both still rising slightly at the end, so no sign of overfitting yet.

### Cost of the head blur
Same model, same 7,722 training clips, same settings, only the blur differs:
**0.816 − 0.772 = 0.044 val macro-F1** (accuracy 0.851 → 0.813). The blurred model keeps about
95% of the unblurred score (0.772 / 0.816) while heads are pixelated. One seed each, so a
difference of ±0.01–0.02 would be within noise; 0.044 is larger than that, and extra seeds are
planned to confirm it. A likely reason for the gap: head direction helps tell enter from exit and
the direction of an action, and the blur removes it.

### Per class (blurred, 35%, val)
| Class | n | Precision | Recall | F1 |
|---|---|---|---|---|
| pick_up | 828 | 0.67 | 0.82 | 0.74 |
| put_down | 781 | 0.74 | 0.72 | 0.73 |
| carry | 409 | 0.76 | 0.44 | 0.56 |
| transfer | 180 | 0.56 | 0.56 | 0.56 |
| enter | 1,046 | 0.93 | 0.89 | 0.91 |
| exit | 1,030 | 0.89 | 0.93 | 0.91 |
| sit_down | 428 | 0.88 | 0.88 | 0.88 |
| stand_up | 418 | 0.88 | 0.89 | 0.89 |

Top confusions (true → predicted): put_down → pick_up 140, carry → pick_up 110, enter → exit 92,
pick_up → put_down 80, carry → put_down 55, exit → enter 47.

### What the errors say
- **Body actions are easy** (enter/exit 0.91, sit_down/stand_up 0.88–0.89). Qwen3-VL confused
  sit_down and stand_up most of the time; the fine-tuned model separates them.
- **Object actions are harder.** carry is missed most (recall 0.44), mostly as pick_up/put_down:
  carrying usually happens right before or after them, so the windows look alike. transfer is the
  smallest class (275 train clips) and involves two people.
- **Time direction** is the main error (put_down ↔ pick_up, enter ↔ exit): the same motion in
  opposite directions.

## Limitations
- In-domain only: all splits share MEVA's site, cameras and actors, and 4 of 6 test hours border a
  training hour (decision 0008), so scores may be somewhat optimistic.
- The blur is Team 1's crop-level fallback, which blurs more than the pose-based head box used at
  deployment; it covers the same pixels or more.
- No background class: every window is forced into one of the 8 classes.
- One seed so far; extra seeds are planned.

Code: `mariam/mvit-actions` at commit `fcf9874` (the runs used the same code before it was
reformatted for the repo's line-length check).

## Reproduce
```
python data/scripts/extract_clips.py meva_windows_v1.jsonl.gz --out CLIPS --split train
python behavior/actions/mvit_train.py --clips CLIPS --out RUN --blur team1 --epochs 6
python behavior/actions/mvit_train.py --clips CLIPS --out RUN --eval-test
```
Outputs per run (not committed): `best.pt`, `last.pt`, `history.csv`, `metrics.json`,
`val_probs.npz` (and `test_metrics.json`, `test_probs.npz` after `--eval-test`).

## Next
Full-data blurred run, one test evaluation, extra seeds, late fusion with P1.
