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
| OSNet fine-tuned | **blurred** | 9 | 15.8 | 36.7 | 23.1 | – |
| OSNet fine-tuned | **blurred** | 12 | **16.7** | **39.6** | **24.7** | **2.0** |

Epoch-9 rows are the test scores logged every 3 epochs (monitoring only, no model was selected on
them). The blurred run stopped after epoch 9 and was resumed from its epoch-9 checkpoint on Dec 12
(same code `ac423c9`, same config, optimizer and schedule state restored) to finish all 12 epochs, so
the 12 vs 12 comparison is now complete.

## What it shows

- Fine-tuning on MEVID multiplies mAP by 6 (4.0 → 24.1).
- **Blurring heads costs about 7 mAP points** after full training (24.1 → 16.7 at 12 epochs; 23.1 →
  15.8 at 9) and about 6 Rank-1 points (45.9 → 39.6), but the blurred model is still about 4 times the
  untrained baseline: it re-identifies people without faces.
- Changed outfit stays near the floor (5.3% mAP visible, 2.0% blurred), as in the MEVID paper: re-ID is for reconnecting a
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

## Missed-head rate of the pipeline's blur (golden A)

**Question:** on frames the system has never seen, how often is a real head left visible?

- **Data:** golden A, 100 hand-labeled MEVA frames (decision 0008), 750 people; the 103 ignore regions
  are skipped. No head boxes were labeled, so each head is approximated by the top 15% of its person box.
  Heads are small: the median approximated head is about 10 px tall.
- **What runs:** the pipeline's own steps (RF-DETR medium → RTMPose → blur, `configs/perception.yaml`),
  on a laptop CPU. Code `perception/privacy/eval_missed_heads.py`, commit `6dfcd63`, PR #32.
- **A head counts as hidden** when at least 50% (or 80%) of its area is blurred.

| People (750) | Count | Missed, ≥ 50% rule | Missed, ≥ 80% rule |
|---|---|---|---|
| All | 750 | 28.9% (25.8–32.3) | 51.2% (47.6–54.8) |
| Found by the detector (IoU ≥ 0.5) | 544 | **11.6%** (9.2–14.5) | 39.0% (35.0–43.1) |
| Never found by the detector | 206 | **74.8%** (68.4–80.2) | 83.5% (77.8–87.9) |

95% Wilson intervals in brackets. By head size (≥ 50% rule): under 10 px 38.6% missed, 10–20 px
18.6%, 20 px and over 18.1%.

**What it shows:** when the detector finds a person, the blur hides their head in 88% of cases. The
privacy hole is detection: the detector misses 27% of people, mostly tiny far-away ones, and they get
no blur at all. A 10 px head is hardly identifiable, so small objects could also be set aside as in
common detection practice; the size split above allows both readings.

**Limits:** the 15%-of-box head is an approximation, wrong for sitting or bending people; its shape
differs from the blur box, which is why the strict 80% rule counts many found people as missed. One
detector setting, one pass over 100 frames.

## Small-person blur (Dec 12)

**Problem found above:** most missed heads are tiny (< 10 px). On small people the pose model often
finds "head" joints in the wrong place, so the existing fallback (blur the top of the box when no head
joint is found) never triggers and the blur lands beside the head.

**Change:** for a person box shorter than `small_person_height_px: 100` (head under ~15 px), the blur
box is the union of the pose head box and the top 30% of the person box (`fallback_top_fraction`).
Taller people are unchanged. Code `perception/privacy/head_box.py`, config `configs/perception.yaml`,
tests in `tests/test_perception.py`. The 100 px cut is a fixed rule from head size, not tuned on golden A.

Same evaluation, same detector (COCO RF-DETR medium), commit `70ee27b`:

| Missed heads | Before (`6dfcd63`) | After (`70ee27b`) |
|---|---|---|
| Found by the detector, ≥ 50% rule (544) | 11.6% (9.2–14.5) | **7.4%** (5.4–9.9) |
| Found by the detector, ≥ 80% rule (544) | 39.0% (35.0–43.1) | **18.9%** (15.9–22.4) |
| All people, ≥ 50% rule (750) | 28.9% (25.8–32.3) | 25.5% (22.5–28.7) |
| Never found by the detector (206) | 74.8% | 73.3% |

By head size (≥ 50% rule): under 10 px 38.6% → 35.0%, 10–20 px 18.6% → 13.2%, 20 px and over
18.1% → 17.4%.

**Caveat:** the reference head is the top 15% of the person box and the new blur covers the top 30% of
small people's boxes, so part of the gain comes from the blur matching the reference's shape. Hand-drawn
head boxes would remove this doubt. People the detector never finds still get no blur, so detection
recall stays the main lever.

## With the fine-tuned detector (Dec 13)

Same evaluation with P1's fine-tuned RF-DETR medium (`checkpoint_best_total.pth`, run
`rfdetr-m-pipeline-final-v1-s0`, set with `FACEBLIND_DETECTOR_WEIGHTS`) and the small-person blur,
commit `e5181ad` (the result file now records which detector ran):

| Missed heads, ≥ 50% rule | COCO, before | COCO + small-person blur | **Fine-tuned + small-person blur** |
|---|---|---|---|
| All people (750) | 28.9% (25.8–32.3) | 25.5% (22.5–28.7) | **7.5%** (5.8–9.6) |
| Found by the detector | 11.6% of 544 | 7.4% of 544 | **5.7%** of 704 (4.2–7.6) |
| Never found by the detector | 74.8% of 206 | 73.3% of 206 | 34.8% of 46 |

Under the strict ≥ 80% rule: all people 51.2% → 35.7% → **18.0%** (15.4–20.9). By head size (≥ 50%
rule): under 10 px 6.4%, 10–20 px 5.4%, 20 px and over 12.9%.

**What it shows:** the fine-tuned detector finds 704 of 750 people (94%, up from 73%), and found people
get blurred, so the share of all heads left visible drops from about 1 in 3.5 to about 1 in 13. This
confirms that detection recall was the main privacy lever. Larger heads (≥ 20 px) are now missed more
often than small ones under this proxy; their pose head box is narrower than the full-width 15% band,
so part of this is the proxy's shape rather than a visible face. Worth checking by eye on the
end-to-end clips.

## Next

- Ahmad (P4): DINOv2 fine-tuned with heads blurred reaches 20.6% mAP vs OSNet's 15.8% (PR #29), on
  the same loader and scoring.
- Detection recall on small people is the main lever for privacy (P1/P2).
- Optional: OSNet with a 15% blur band, to separate over-blurring from the face's own value.
