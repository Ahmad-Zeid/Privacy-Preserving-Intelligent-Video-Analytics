# P3 results: face-free re-ID with OSNet on MEVID

Rozan Wehbe (P3), Dec 2026. Code: `perception/reid/`, configs `configs/reid/`, PR #8 (merged).

## Question

Can a re-ID model recognise the same person again from body and clothes alone, with the head blurred
the way our pipeline blurs it? How much accuracy does blurring cost?

## Setup

- **Data:** MEVID (Kitware, MEVA footage, CC BY 4.0). Train: 104 people, 6,338 tracklets. Test: 54
  different people, 316 query tracklets against the gallery. Scoring follows MEVID: same-camera matches
  ignored; reported for all matches, same outfit, and changed outfit.
- **Model:** OSNet x1.0, ImageNet weights (torchreid), fine-tuned with softmax (label smoothing 0.1),
  Adam lr 3.5e-4, 2 warm-up epochs then cosine, 12 epochs, 8 frames per tracklet, 256×128, P16×K4.
  One tracklet = mean of 8 frame embeddings. Seed 0, free Colab T4.
- **Blur ablation:** the top 25% of every crop blurred with the pipeline's own blur
  (`blur_crop_head`), in training and test.

## Results (%, seed 0, commit `ac423c9`)

| Model | Heads | Epochs | mAP | Rank-1 | Same-outfit mAP | Changed-outfit mAP |
|---|---|---|---|---|---|---|
| ImageNet OSNet, no MEVID training | visible | 0 | 4.0 | 10.4 | 5.8 | 1.1 |
| OSNet fine-tuned | visible | 12 | 24.1 | 45.9 | 33.3 | 5.3 |
| OSNet fine-tuned | visible | 9 | 23.1 | 43.7 | 31.7 | – |
| OSNet fine-tuned | **blurred** | 9 | **15.8** | **36.7** | **23.1** | – |

Epoch-9 rows are the test scores logged every 3 epochs (monitoring only, no model was selected on
them). The blurred run was stopped by Colab after epoch 9, so the fair comparison is epoch 9 vs 9;
the visible run gained only 1 mAP point from epoch 9 to 12.

## What it shows

- Fine-tuning on MEVID multiplies mAP by 6 (4.0 → 24.1).
- **Blurring heads costs about 7 mAP points (23.1 → 15.8) and 7 Rank-1 points**, but the blurred model
  is still about 4 times the untrained baseline: it re-identifies people without faces.
- Changed outfit stays near the floor (5.3% mAP), as in the MEVID paper: re-ID is for reconnecting a
  person within one video, not across outfit changes.

## Findings on the way

- **Batch-hard triplet collapsed OSNet on MEVID** at both lr 1.5e-3 and 3.5e-4: within epoch 1 every crop
  got the same embedding (feature spread → 0) and the loss sat at ln(104) + margin ≈ 4.9, the
  classifier guessing the class prior. Softmax alone (torchreid's default for OSNet) trains cleanly. The
  run now stops itself when the feature spread stays under 0.01.
- An identity sampler that drew only K images per person per epoch made epochs of 384 images; fixed to
  use every image once per epoch.

## Limits

- One seed; 316 queries, so differences of 1–2 points are within noise.
- The 25% band also hides hair and shoulders, so part of the 7-point drop may come from over-blurring,
  not from the face. A 15% band or a pose-based head box would separate the two.
- MEVID is the same facility as our test footage (in-domain); Airbus footage will differ.

## Next

- Ahmad (P4): DINOv2 on the same loader and scoring (`mevid.py`, `reid_metrics.py`) for the CNN vs
  transformer table.
- Missed-head rate of the pipeline's blur on the golden frames (PR #15).
