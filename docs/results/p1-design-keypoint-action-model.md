# P1 design: keypoint-only action model, person-size analysis, late fusion (one page, DRAFT)

**Owner:** @HananZ29. **Status:** draft. **Needs:** one teammate's comment before the full extraction
and training (Work Plan p. 5). Reviewer: P3 (@Tia-Charaf) reviews action work (WP p. 6); P2
(@mms161) for the data, class and fusion interface. Requirements: A1–A8, B1, C1–C3 in
[p1-traceability.md](p1-traceability.md).

## What we try
1. **Pose (A1–A2).** RTMPose-m body7 through rtmlib, the same model, input size and keypoint
   threshold as Team 1 (`configs/perception.yaml` `privacy`), so training poses match what the
   pipeline produces. It runs on the actor's MEVA ground-truth box in each manifest frame (P2's
   `meva_windows_v1.jsonl`, 10 fps). Only keypoints and boxes are saved (`.npz`), never pixels.
   Code: `behavior/actions/pose_extract.py`.
2. **Model (A3).** ST-GCN on 17 COCO joints (`configs/actions/stgcn_pose.yaml`), trained from
   scratch, no pixels and no object input. Input window: 32 points at 10 fps (3.1 s). Coordinates
   are centred on the hips and divided by the person's box height, so the model sees motion and
   body shape, not image position or camera distance. Training uses flip and ±10 % scale jitter,
   class-weighted cross-entropy (weights from train only), AdamW and a cosine schedule for 60
   epochs. The checkpoint kept is the epoch with the best **val** macro-F1. The `stgcn_pose_object`
   variant (+2 object-corner nodes) is an optional extension, run only if the required rows are done.
3. **Person size (B1).** Size = median actor box height in original-frame pixels per window. The
   bins are chosen by Hanan from the **train** distribution (P1.0 section D) before any score is
   seen; the old default [100, 200] px stays provisional until then. Each bin reports n, class
   support, accuracy and macro-F1 (macro-F1 only when n ≥ 20).
4. **Fusion (C1–C3).** Weighted average of P1 and P2 probabilities, aligned by `sample_id` and
   class order. The order is P2's (`clip_loader.LABEL_TO_IDX`) and a test enforces it. The weight is
   chosen on **val** only. One table: keypoint, RGB, VLM and fusion on the same test IDs, plus the
   keypoint vs RGB gap (privacy headline).

## How we'll know it worked
- **Pilot (subset, labelled `pilot`, never reported):** pose found on most boxed frames; joint
  confidence plausible; skeleton plots look like the action; a tiny train subset can be overfit
  (training loss → ~0), which shows the pipeline learns at all.
- **Full run, one seed (Gate Dec 6):** val macro-F1 clearly above the class-prior baseline
  (predicting the majority class gives a macro-F1 near 0.05 for 8 classes), per-class accuracy, a
  confusion matrix, and two failure cases.
- **Reported rows:** 3 seeds; test scored once, after selection on val.

## Decisions and their grounding (2026-12-06)
Approved: full CPU extraction, `min_pose_points: 0`, height bins `[50, 100, 200]`, count-only
baseline. Open: window length. Each consequential decision below separates **[lit]** what a
peer-reviewed source supports from **[hyp]** what is a project-specific hypothesis or choice.
Data evidence: `p1.0-meva-action-data.md` §5–6 (train/val only).

**References** (only the findings stated here are claimed; none fixes our parameters)
- [G20] Geirhos et al., Shortcut learning in deep neural networks, *Nature Machine Intelligence*
  2:665–673, 2020. doi:10.1038/s42256-020-00257-z
- [D22] Duan et al., Revisiting Skeleton-based Action Recognition, *CVPR* 2022.
  https://openaccess.thecvf.com/content/CVPR2022/html/Duan_Revisiting_Skeleton-Based_Action_Recognition_CVPR_2022_paper.html (arXiv:2104.13586)
- [H19] Hooker et al., A Benchmark for Interpretability Methods in Deep Neural Networks, *NeurIPS*
  2019. https://proceedings.neurips.cc/paper/2019/hash/fe4b8556000d0f0cae99daa5c5c5a410-Abstract.html
- [Y18] Yan et al., Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action
  Recognition, *AAAI* 2018. doi:10.1609/aaai.v32i1.12328
- [GE17] Geifman & El-Yaniv, Selective Classification for Deep Neural Networks, *NeurIPS* 2017.
  https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html

**D-W1. Treat the posed-point count as a candidate shortcut and test for it out of distribution.**
- [lit] [G20]: shortcuts are decision rules that do well on the standard (i.i.d.) test but fail to
  transfer to other conditions; the authors recommend o.o.d. tests to detect them.
- Applies because MEVA boxes (hence poses) exist only inside the activity, so a window's posed
  count encodes duration and class; Team 1's continuous tracks fill every window, so the cue is
  absent at deployment, which is the transfer condition [G20] describes.
- Evidence: count-only val macro-F1 0.249 / 0.184 / 0.139 at 32 / 16 / 8 points (chance 0.125).
- Limits: [G20] is a perspective; it gives no method to choose a window. A cue that *exists* need
  not be *used*: that is what D-W3 measures.

**D-W2. Do not resample activity frames to a fixed length.**
- [lit] [D22] uses uniform sampling (n equal segments, one random frame each) for PoseConv3D and
  states it better keeps the global dynamics of a clip. This is the literature-supported form of
  fixed-length resampling, for trimmed clips.
- [hyp] In MEVA the clip boundaries are the activity annotation. Resampling them to a fixed length
  makes tempo carry duration: the length cue stays at 0.263 (upper bound; tempo factor 0.22–5.6
  by class). A deployed track has no activity boundaries, so the transform cannot be applied the
  same way. This is our analysis, not a finding of [D22].
- Alternative kept open: uniform sampling at deployment over a fixed-duration window (constant
  factor) is compatible, but then it equals a fixed native-tempo window.

**D-W3. Compare 8/16/32-point windows under identical training, with a probe and controls.**
- [lit] [H19]: removing input features at test time confounds lost information with distribution
  shift; they retrain on the modified data (ROAR) before concluding.
- Design (`window_study.py`, val only): same base config, seed, epochs and optimiser; only
  `data.frames` changes. Conditions: `original`; `central_k` (keep the 8 posed points nearest the
  centre: count equalised, outer motion also removed); `freeze` control (count kept, motion
  removed). Diagnostics: count-only baseline, count-rule agreement, per-class accuracy, coverage,
  abstentions. ROAR-style reference: the 8-point model, trained on the same posed frames that
  `central_k` leaves to the longer models.
- Interpretation rule [hyp]: count reliance is *suggested* when, for a long-window model,
  `central_k` drops below the 8-point reference, count-rule agreement rises under `central_k`,
  and `freeze` keeps a score well above posture-only levels. Agreement of these signals is
  diagnostic evidence, not causal proof (each intervention also removes real motion).
- Limits: the 8-point reference differs in window length as well as information, so it is an
  approximation of ROAR. The temporal kernel (9) is longer than an 8-point window. One seed first
  (WP X4).
- Robustness context [lit] [D22] Table 4: dropping one limb keypoint per frame (p = 1) lowers a
  GCN (MS-G3D, FineGYM) from 92.0 to 77.7 Mean-Top1 while PoseConv3D loses < 1 %, and
  keypoint-drop training narrows the GCN gap. So a GCN is sensitive to missing joints; the
  alternatives are drop augmentation or a heatmap model. [D22] tests keypoints, not missing
  frames, and uses trimmed clips.

**D-E. Empty skeleton sequences: never trained on; in evaluation, abstain and count as wrong.**
- [hyp] project rule, chosen to keep metrics at full coverage and rows aligned for fusion; it
  mirrors deployment, which skips windows below `inference.min_pose_frames`.
- [lit] related framing [GE17]: a classifier with a reject option is described by selective risk
  and coverage. We report full-coverage scores (rejections counted as errors) plus the number of
  abstentions per class; a risk–coverage view is an alternative.
- Consistency: macro-F1 and per-class recall count abstentions in the support; confusion matrices
  have no column for them (`abstained_per_class` is reported beside); fusion gives empty rows
  uniform probabilities, so P2 decides, and scores single models with the abstentions.

**Model** [lit] ST-GCN [Y18], trained from scratch on 17 COCO keypoints (architecture source only).

## Run integrity (2026-12-07)
The first window-study launch is excluded: two processes (an orphaned kernel of an interrupted
driver and a relaunch) wrote the same run folders, so its W8/W16 numbers are not reported. The
rerun (`runs/window-study-r2`) uses the same design; only execution changed: the driver kills its
kernel on interrupt, each run folder has one writer (`runlock.py`), and poses are read from a local
copy verified by hash and against the extraction manifest (`pose_cache.py`).

## Resolved in code (2026-12-06)
- **Window position:** `pose_extract` saves `activity_t` (from `activity_span`) and
  `PoseSample.window` places the window on the annotated activity (test
  `test_window_is_placed_on_the_annotated_activity`).
- **Test evaluation:** `train.py` scores only val unless `--eval-test` / `eval_test=True`; W&B tag
  `dev` vs `test-scored`. `configs/actions/pose_extraction.yaml` extracts train + val only.
- **Extraction memory:** `extract` streams frames per video (seeking over long gaps) instead of
  holding them in RAM; the pilot notebook checks seek = sequential decoding on real MEVA video.

## Blocked by teammates
- **Fusion inputs (P2):** P2's `clip_loader` gives the RGB model the whole padded span, while the
  ST-GCN scores a centred window (length pending D-W3). Fusion matches by `sample_id`; `fusion.py`
  also refuses when both files carry `window_ends` that differ. To settle with P2 once their
  `val_probs.npz` exists: same window, or per-instance fusion with different inputs (stated in the report).
- **Golden overlap:** all 101 golden clips are in P2's test split (95 % of test rows). Mariam and
  Nour have to decide before any test number is produced.
- P2's MViTv2-S and Qwen3-VL probabilities on the same IDs, for fusion and the comparison table.
- Split v1 is frozen (P2, `a0efef8`): 8 classes, v0 rows unchanged plus enter/exit; golden clips still in test.

## Compute (estimates, to be replaced by pilot measurements)
- **Extraction:** about 20k windows × ~33 frames, pose only on boxed frames. Estimated a few hours
  on Colab, mostly video decoding from Drive; it resumes after a disconnect (existing `.npz` are
  skipped).
- **Training:** about 14k windows, small model; estimated well under 1 GPU-hour per seed on a T4.
- **Fusion:** CPU, seconds.
