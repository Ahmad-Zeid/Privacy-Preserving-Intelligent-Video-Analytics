# Team 1 re-ID comparison: frozen DINOv2, OSNet, fine-tuned DINOv2

Ahmad Zeid (P4) with Rozan Wehbe (P3), Dec 2026. This page puts the three re-ID models of the scope
(`docs/project-scope.md` §3, component 2) in one table. Per-model details:
[p3-reid-head-blur.md](p3-reid-head-blur.md) (OSNet, P3), PR #29 (DINOv2, P4),
[p4-tracker.md](p4-tracker.md) (re-ID inside the tracker).

## Question

Can a model recognise the same person again from body and clothes alone, with the head blurred as
our pipeline blurs it? Which kind of model does it best: a convolutional network made for re-ID
(OSNet) or a general vision transformer (DINOv2), and does the transformer need training at all?

## Setup (identical for every trained row)

- **Data:** MEVID (Kitware, MEVA footage, CC BY 4.0). Train: 104 people, 6,338 tracklets. Test: 54
  other people, 316 query tracklets against the gallery. MEVID protocol: same-camera matches ignored;
  scores for all matches, same outfit, changed outfit.
- **Head blur:** the top 25% of every crop blurred with the pipeline's own `blur_crop_head`, in
  training and in test.
- **Training:** P3's loop (`perception/reid/train_osnet.py`) for both models: softmax loss with label
  smoothing 0.1, P16×K4 batches, 8 frames per tracklet averaged into one embedding, 2 warm-up epochs
  then cosine, 12 epochs, seed 0, free Colab T4. DINOv2 only adds its own learning rates
  (`param_groups`: pretrained blocks 3.5e-5, new classifier 3.5e-4 = OSNet's rate).
- **Models:**
  - OSNet x1.0 from ImageNet weights (torchreid), all layers trained, 256×128.
  - DINOv2 ViT-S/14 (Meta, Apache 2.0): last 4 of 12 blocks trained (7.1M of 22.1M parameters),
    the first 8 kept as Meta trained them; 252×126 (multiples of 14). Config
    `configs/reid/dinov2_vits14_mevid_blur.yaml`.
- **Metrics:** mAP (how high, on average, the right person's tracklets rank among all candidates)
  and Rank-1 (share of queries whose top match is the right person).

## Results (MEVID test, %, one seed)

| Model | Trained on MEVID | Heads | mAP | Rank-1 | Same-outfit mAP | Changed-outfit mAP | Source |
|---|---|---|---|---|---|---|---|
| OSNet (ImageNet only) | no | visible | 4.0 | 10.4 | 5.8 | 1.1 | P3, `ac423c9` |
| DINOv2 frozen | no | visible | 2.8 | 7.3 | 3.1 | 1.2 | P4, `3e4c352` |
| DINOv2 frozen | no | blurred | 2.7 | 5.1 | 3.3 | 1.1 | P4, `3e4c352` |
| OSNet fine-tuned | 12 epochs | visible | 24.1 | 45.9 | 33.3 | 5.3 | P3, `ac423c9` |
| OSNet fine-tuned | 12 epochs | blurred | 16.7 | 39.6 | 24.7 | 2.0 | P3, `ac423c9` (resumed from epoch 9, PR #56) |
| **DINOv2 fine-tuned** | 12 epochs | **blurred** | **20.6** | **47.5** | **29.9** | 2.8 | P4, `3e4c352` |

Weights and `metrics.json`: Drive `faceblind-va/runs/dinov2-vits14-mevid-blur-s0/` (DINOv2) and P3's
OSNet run folders.

## What it shows

1. **Off-the-shelf features are not re-ID.** Frozen DINOv2 (2.7–2.8 mAP) and ImageNet OSNet (4.0)
   are near chance: a general image model sees "a person", not "this person".
2. **Training on MEVID is what makes re-ID work:** ×6 for OSNet, ×7.6 for DINOv2 (blurred).
3. **With heads blurred, the transformer wins:** fine-tuned DINOv2 beats fine-tuned OSNet by
   +3.9 mAP, +7.9 Rank-1 and +5.2 same-outfit mAP, at the same epochs, data and loss. Its Rank-1
   (47.5) even passes OSNet with heads *visible* (45.9).
4. **The price of privacy is measurable and moderate:** blurring heads costs OSNet 7.4 mAP
   (24.1 → 16.7). The blurred models still find the right person first about 40–48% of the time
   among 54 people, against 5–10% untrained.
5. **Changed outfit stays at the floor (2–5% mAP) for every model**, as in the MEVID paper. This is
   by design for us: re-ID only reconnects a person inside one video (a project privacy rule: track IDs are
   never linked across videos or days), where the outfit does not change.

Same-outfit mAP is the column that matters for the tracker. Fine-tuned DINOv2 with heads blurred is
therefore the model used in the pipeline (`configs/perception.yaml`, `FACEBLIND_REID_WEIGHTS`).

## Re-ID inside the tracker (motion-only vs appearance-aware)

Full detail in [p4-tracker.md](p4-tracker.md). In short:

- **Golden B (6 windows of 10 s): no change.** People IDF1 86.5 with or without re-ID (COCO
  detector), 91.6 with the fine-tuned detector. In 10 s nobody leaves for longer than the tracker's
  3 s memory, so re-ID has nothing to reconnect. This is a limit of the test set, not a result
  against re-ID.
- **Long footage (checked cases, no identity labels):** on MEVA G331 (1 min) a woman who leaves her
  bag and comes back got 3 IDs from motion-only tracking, so her bag stayed "abandoned". Offline
  stitching with fine-tuned DINOv2 joins her three pieces (similarity 0.92–0.95 to herself, ≤ 0.29
  to anyone else) and the false alert disappears. Frozen DINOv2 misses her. In the G423 crowd,
  stitching makes no wrong join; the frozen model's online re-linker makes 3.
- So the fine-tuned model is what makes appearance-aware tracking work, and its effect shows up in
  the *events*, not in the short-window IDF1.

## Limits

- One seed per model; 316 queries, so gaps of 1–2 points are noise. The DINOv2–OSNet gap (+3.9 mAP,
  +7.9 Rank-1) is larger than that, but a second seed would make it firm.
- Not run: fine-tuned DINOv2 with heads visible (the blur cost is measured on OSNet only).
- The 25% band also hides hair and shoulders, so part of the blur cost may be over-blurring rather
  than the face itself.
- MEVID is the same facility as our test footage (in-domain); Airbus footage will differ.
- The tracker effect is shown on checked long clips, not scored: no long clip has identity labels.
