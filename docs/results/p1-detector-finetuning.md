# P1 results: fine-tuning RF-DETR on SAM 3 labels, and speeding up serving

Owner: Ward (P1). Period: Dec 5-7, 2026. Branch: `ward/detector-v2` (not merged into `main` yet).
Everything below was measured; numbers are copied from the runs' score files. Read this before
changing the detector, its training, or the AWS server.

## Bottom line

1. **People get clearly better with fine-tuning.** Person AP on held-out validation videos: original
   0.440 → **0.506** (+15%) with a person-only model; AP50 0.724 → 0.836. Every fine-tuned model in
   every run beat the original on person.
2. **Objects do not.** Fine-tuning on SAM 3 labels made bags, bottles and books *worse* than the
   original COCO model in every multi-class run (10 multi-class trainings and 3 weight blends, trying 7
   different remedies). Fewer, well-labeled
   COCO classes narrowed the gap: with 6 classes backpack tied the original (0.316 vs 0.324) but
   handbag stayed far below (0.079 vs 0.171).
3. **Best measured setup: two models** — person from the person-only model, everything else from the
   original. Mean AP over the pipeline's 4 classes: **0.307 vs 0.290** (clean), 0.270 vs 0.254 (damaged),
   and no class loses. Not built in the pipeline yet.
4. All of this is on 20 training videos (1,216 pictures) scored against SAM 3 labels. **Next:** train
   person-only (and 6-class) on all 324 training videos and score on golden A (hand labels), with the
   notebook `notebooks/team1/wh-rfdetr-pseudolabel.ipynb` on this branch.
5. **Serving is 2.5× faster on the GPU server** after moving head keypoints to the GPU (onnxruntime-gpu
   1.32 silently ran on the CPU; pinned to 1.22): 15 s clip 101 s → 48 s, 4.8 frames/s.

## How scores are computed

- `evaluation/team1/detection_map.py` `compare()`: COCO mAP (AP@[.5:.95]) via pycocotools, per class,
  on **clean** pictures and on the same pictures **damaged** (blur, noise, dark, low-res, JPEG:
  `perception/detector/damage.py`). "All known" = mean over classes the original COCO model knows.
- `gain` = fine-tuned minus original over the classes the original knows, with a paired bootstrap 95%
  range over videos (`gain_range`).
- Ground truth in the small tests = **SAM 3's labels** on 20 validation videos (312 pictures). This favors
  the fine-tuned model (it learned from SAM 3), so a loss here is a real loss; a win must still be
  confirmed on golden A.
- Model: RF-DETR **Medium** (33.7M parameters, COCO-pretrained, Apache 2.0) for every run.

## Data and labels

- MEVA, Team 2's provisional split by date and hour: 324 train, 149 valid, 111 test clips
  (`data/splits/detector_*.txt`). Golden A/B come from the test clips.
- SAM 3 labels (`configs/labeling/sam3_pseudo_v1.yaml`, output `labels/sam3_pseudo_v4`): 13 classes
  (person, backpack, handbag, suitcase, briefcase, shopping bag, box, laptop, cell phone, bottle,
  umbrella, book, stroller), score ≥ 0.5, duplicate IoU 0.7, one frame every 5 s (train) / 20 s
  (valid, test), saved at max width 1280.
- Labeled so far: 180 videos (60 per group, about 5,600 frames) on Colab, Dec 5-6, backed up on the
  Colab Google Drive (`faceblind-va/data/labels/sam3_pseudo_v4/*.tar`); plus 20 train + 20 valid videos
  on the AWS training computer's disk (`~/ab/data/labels/sam3_small_ab`) for the small tests.

Boxes SAM 3 drew on the small set (this decided which classes to keep):

| Class | Train boxes (1,216 pictures) | Train pictures with it | Valid boxes (312 pictures) | COCO class? |
|---|---|---|---|---|
| person | 14,409 | 847 | 2,876 | yes |
| bottle | 700 | 316 | 146 | yes |
| backpack | 563 | 364 | 88 | yes |
| handbag | 239 | 165 | 96 | yes |
| suitcase | 213 | 170 | 100 | yes |
| box | 178 | 114 | 84 | no |
| cell phone | 82 | 77 | 60 | yes |
| stroller | 59 | 38 | 29 | no |
| book | 44 | 41 | 33 | yes |
| shopping bag | 10 | 9 | 5 | no |
| briefcase | 1 | 1 | 2 | no |
| laptop | **0** | 0 | 35 | yes |
| umbrella | **0** | 0 | 2 | yes |

Decision (Ward, Dec 7): train only COCO classes with enough boxes: **person, backpack, handbag,
suitcase, bottle, cell phone** (`labels.classes` in the detector configs; the labels themselves are
unchanged). Recount on all videos (notebook block 4b) before fixing the list for good.

## Run 0: first full fine-tune on Colab (Dec 5-6, T4)

- Labels: 60 videos per group, 13 classes. Config `rfdetr_m_pseudolabel.yaml` (v1): batch 4 × grad
  accum 4, lr 1e-4, 40% damaged pictures, early stopping patience 5, up to 20 rounds.
- Original model on the valid videos (block 5), clean: person 0.478, backpack 0.296, handbag 0.176,
  suitcase 0.297; all known 0.221; all 13 classes 0.153. Damaged: all known 0.182, all 0.126.
- Training (RF-DETR's own validation mAP over all 13 classes, damaged valid): 0.087, 0.104, 0.107,
  **0.107** (round 4, best), 0.105, 0.105, 0.105, 0.106 → stopped itself after round 8. ~7.3 min a round.
- Never scored against the original with the same scorer (block 8 not run).
- **Bug found afterwards:** when the class count shrinks, RF-DETR keeps COCO's *first* class rows
  (`_resize_linear` truncates). Our backpack (id 2) started as COCO's *bicycle*, handbag as *car*,
  suitcase as *motorcycle*; only person kept its knowledge. Fixed by `perception/detector/coco_start.py`
  (`coco_start` in the configs): each class starts from the COCO row with its name (verified: trained
  backpack row has cosine 1.0 with COCO's backpack row, 0.31 with bicycle).

## The small controlled tests (Dec 6-7)

Same 20 train / 20 valid videos for every run, same scorer, 10 rounds, no early stopping, 40% damaged,
`batch_size: auto` (8 × 2 on the L40S, 4 × 4 on the T4; always 16 pictures per update), lr 1e-4 unless
noted. Runs A-I on an AWS L40S (`g6e.xlarge`), J-K on a T4 (`g4dn.xlarge`, no L40S capacity that day).
Scripts lived on the training computer (`~/faceblind/ab_test*.py`); their settings are all listed here.

| Run | What changed | Train time |
|---|---|---|
| A | old start (COCO's first rows), 13 classes | 6.8 min |
| B | `coco_start` fix, 13 classes | 6.0 min |
| C | B + frozen backbone (`freeze_encoder`) | 5.0 min |
| D | B + 5× lower learning rate (lr = lr_encoder = 2e-5) | 5.9 min |
| E | C + D (frozen backbone and low lr) | 5.2 min |
| W30/W50/W70 | weight blending (WiSE-FT): a·B + (1−a)·B's start, a = 0.3/0.5/0.7, no training | – |
| F | B + the original model's own boxes (score ≥ 0.5, not overlapping a SAM 3 box) added to training labels | 6.1 min |
| G | F + repeat-factor sampling of rare classes (t = 0.1; 1,216 → 1,334 pictures) | 6.2 min |
| H | 9 COCO classes only (briefcase, shopping bag, box, stroller removed) | 6.1 min |
| I | pipeline's 4 classes; briefcase + shopping bag counted as handbag | 5.7 min |
| J | **person only** | 17.5 min (T4) |
| K | **6 classes**: person, backpack, handbag, suitcase, bottle, cell phone | 17.3 min (T4) |

### Clean pictures (AP@[.5:.95] against SAM 3 labels, 20 valid videos)

| Class | Original | A | B | C | D | E | W70 | F | G | H | I | J | K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| person | 0.440 | 0.499 | 0.500 | 0.480 | 0.481 | 0.463 | 0.488 | 0.505 | 0.503 | 0.494 | 0.503 | **0.506** | 0.484 |
| backpack | **0.324** | 0.294 | 0.233 | 0.322 | 0.134 | 0.258 | 0.029 | 0.242 | 0.224 | 0.222 | 0.273 | – | 0.316 |
| handbag | **0.171** | 0.127 | 0.099 | 0.116 | 0.070 | 0.087 | 0.075 | 0.104 | 0.111 | 0.086 | 0.099 | – | 0.079 |
| suitcase | **0.225** | 0.179 | 0.162 | 0.174 | 0.091 | 0.051 | 0.096 | 0.136 | 0.105 | 0.164 | 0.182 | – | 0.202 |
| bottle | **0.173** | 0.079 | 0.074 | 0.018 | 0.065 | 0.020 | 0.066 | 0.061 | 0.066 | 0.066 | – | – | 0.070 |
| cell phone | **0.011** | 0.003 | 0.003 | 0.002 | 0.004 | 0.003 | 0.002 | 0.004 | 0.008 | 0.007 | – | – | 0.004 |
| book | **0.277** | 0.000 | 0.006 | 0.005 | 0.011 | 0.021 | 0.003 | 0.005 | 0.002 | 0.003 | – | – | – |
| laptop | **0.085** | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | – | – | – |
| box | 0.000 | 0.015 | 0.021 | 0.013 | 0.005 | 0.035 | 0.020 | 0.005 | 0.018 | – | – | – | – |
| stroller | 0.000 | 0.002 | 0.068 | 0.034 | 0.001 | 0.000 | 0.007 | 0.015 | 0.091 | – | – | – | – |
| all known | **0.190** | 0.131 | 0.120 | 0.124 | 0.095 | 0.100 | 0.084 | 0.117 | 0.113 | – | – | – | – |

W30 and W50 were near zero on everything (person 0.000 and 0.077): see the note on blending below.

### Damaged pictures

| Class | Original | A | B | C | D | E | W70 | F | G | H | I | J | K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| person | 0.421 | 0.481 | 0.484 | 0.461 | 0.460 | 0.445 | 0.467 | **0.487** | 0.483 | 0.474 | 0.483 | 0.485 | 0.464 |
| backpack | **0.293** | 0.268 | 0.208 | 0.292 | 0.183 | 0.245 | 0.043 | 0.201 | 0.231 | 0.218 | 0.258 | – | 0.253 |
| handbag | 0.097 | **0.111** | 0.082 | 0.089 | 0.053 | 0.057 | 0.060 | 0.079 | 0.097 | 0.072 | 0.090 | – | 0.058 |
| suitcase | **0.205** | 0.175 | 0.160 | 0.169 | 0.096 | 0.068 | 0.122 | 0.134 | 0.124 | 0.173 | 0.167 | – | 0.196 |
| bottle | **0.091** | 0.054 | 0.058 | 0.013 | 0.038 | 0.010 | 0.045 | 0.045 | 0.042 | 0.040 | – | – | 0.041 |
| book | **0.226** | 0.000 | 0.007 | 0.012 | 0.012 | 0.039 | 0.004 | 0.006 | 0.003 | 0.002 | – | – | – |
| all known | **0.153** | 0.121 | 0.111 | 0.115 | 0.094 | 0.096 | 0.083 | 0.106 | 0.110 | – | – | – | – |

### Gain over the original (classes it knows, clean, with 95% range over 20 videos)

A −0.058 [−0.101, −0.008]; B −0.070 [−0.111, −0.008]; C −0.065 [−0.108, −0.006];
D −0.095 [−0.144, −0.026]; E −0.089 [−0.130, −0.036]; W30 −0.180; W50 −0.164;
W70 −0.105 [−0.168, −0.023]; F −0.072 [−0.116, −0.001]; G −0.076 [−0.117, −0.009].
All ranges are below 0: the multi-class fine-tunes are really worse overall, not by luck.

### Mean of the pipeline's 4 classes (person, backpack, handbag, suitcase)

| Model | Clean | Damaged |
|---|---|---|
| Original | 0.290 | 0.254 |
| B (13 classes, fix) | 0.248 | 0.233 |
| H (9 COCO classes) | 0.242 | 0.234 |
| I (4 classes) | 0.264 | 0.250 |
| K (6 classes) | 0.270 | 0.243 |
| **J person + original for the rest** | **0.307** | **0.270** |

Person-only (J) AP50: clean 0.724 → **0.836**, damaged 0.703 → **0.819**.

### RF-DETR's own validation mAP per round (all 13 classes, damaged valid)

A: 0.061, 0.075, 0.084, 0.081, 0.086, 0.092, 0.094, 0.094, 0.094, 0.093.
B: 0.051, 0.079, 0.081, 0.082, 0.083, 0.086, 0.089, 0.090, 0.092, 0.094.
The `coco_start` fix does not show in these curves; its effect is erased within the first round.

## What we learned (and what we ruled out)

- **Cause is not missing labels.** F added the original model's confident boxes that SAM 3 had missed:
  only 6 boxes in 1,216 pictures. SAM 3 is not leaving objects unlabeled, so "the model is punished for
  being right" (the textbook cause of forgetting) is not our problem.
- **Cause is not training too hard.** Lower learning rates (D, E) were worse, not better. Freezing the
  backbone (C) kept backpack but lost bottle.
- **Classes outside COCO are not the main cause.** Removing them (H) changed nothing; using only the
  pipeline's 4 (I) or 6 well-labeled COCO classes (K) helped a little.
- **Most likely cause: too few examples per object class in 20 videos, and none at all for some**
  (laptop 0, umbrella 0, book 44). Person, with 14,409 boxes, improves every time. More videos is the
  untested remedy: the full set has 16× the pictures.
- **Weight blending (WiSE-FT) failed for a technical reason, not a fair test:** blended checkpoints
  collapsed (person 0.000 at a = 0.3). The start checkpoint (COCO layout) and RF-DETR's training
  checkpoint probably store the 13 query groups differently, so the blend mixes unrelated rows. 509 of
  510 tensors had matching shapes, so it looked valid. Count it as untested.
- The `coco_start` fix is correct and kept, but it is not what limits accuracy.

## Speed and cost measurements

Labeling and training:

| | Colab / AWS T4 | AWS L40S (`g6e.xlarge`) |
|---|---|---|
| SAM 3, seconds per frame | 1.7 | **0.6** (2.8×) |
| RF-DETR Medium training, per picture | ~110 ms (from 7.3 min a round) | **23 ms** (4.7×; stand-in pictures, GPU busy ~50%: 4 CPU cores are the limit) |
| Price per hour (Frankfurt) | $0.658 | $2.327 |

- The L40S needs PyTorch's CUDA 12.6 build: the default build (2.15, cu132) failed with
  `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED` on the Deep Learning Base AMI.
- `perception/speed_test.py` (notebook block 3b) measures both and predicts hours and $ for the whole job
  before any long run.

Serving (15-second bus clip, ~12 people a frame, 170 frames):

| Server | Frames/s | Notes |
|---|---|---|
| CPU `m7i-flex.large` | 0.87 | |
| GPU `g4dn.xlarge` (T4), detector on GPU only | 1.66 → 2.02 | RF-DETR 36 ms/frame, pose + blur 319 ms/frame (RTMPose on CPU, one person at a time) |
| GPU, `pose_device: auto` with onnxruntime-gpu 1.32 | 1.89 | no gain: 1.32 needs CUDA 13, silently fell back to CPU |
| **GPU, onnxruntime-gpu pinned to 1.22 (CUDA 12)** | **4.77** | pose 320 → 96 ms/frame; clip 101 s → **48 s**; ≈3 min per video-minute, ≈$0.04 per video-minute |

## AWS

- Account on the paid plan, all costs covered by credits so far (Nov $32.11, Dec to the 7th $17.26;
  about $145 left on Dec 7). The small tests cost about $5-6 in total.
- Quotas (Frankfurt): G instances 4 vCPUs (granted Dec 5; enough for one `g4dn.xlarge` or `g6e.xlarge`).
  Requested Dec 7: G → 16 and P → 16 (one H100, `p5.4xlarge`, $8.60/h in Frankfurt), both "case opened".
- Training computer: `serving/deploy/terraform/train.tf` (L40S, VS Code over SSH through Session
  Manager, idle stop after 60 min, 150 GB disk). Guide: `serving/deploy/README.md`. On Dec 7 Frankfurt
  zone c had no free L40S, A10G or L4 for hours; the same computer was switched to a T4 (stopped
  instances can change type in the same zone and keep their disk). `train_zone` / `train_ami` variables
  allow moving it to another zone from a disk image if needed.
- Do not run `tofu apply` from `main` until this branch is merged: `main` has no `train.tf` and would
  delete the training computer.

## Next steps

1. Colab (A100 or G4), notebook on this branch: label all 584 videos (block 4), recount classes (4b),
   train **person-only** on all 324 training videos (block 6), optionally **6 classes** (block 7), score
   on test videos (8) and **golden A** (8b), summary (9).
2. If person-only beats the original on golden A: build the two-model detector (person from the
   fine-tuned checkpoint, other classes from the original; one setting in `configs/perception.yaml`),
   upload the weights (`serving/deploy/aws.sh weights`), deploy, update the report.
3. If the 6-class model catches up on bags with all the data: use it alone instead.
4. Do not retry the remedies above on 20 videos; they are ruled out at that size.
