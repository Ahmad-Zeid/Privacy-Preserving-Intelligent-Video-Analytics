# P1 design: keypoint-only action model, person-size analysis, late fusion (one page, DRAFT)

**Owner:** @HananZ29. **Status:** draft. **Needs:** one teammate's comment before the full extraction
and training (Work Plan p. 5). Reviewer: P3 (@Tia-Charaf) reviews action work (WP p. 6); P2
(@mms161) for the data, class and fusion interface. Requirements: A1–A8, B1, C1–C3 in
[p1-traceability.md](p1-traceability.md).

## What we try
1. **Pose (A1–A2).** RTMPose-m body7 through rtmlib, the same model, input size and keypoint
   threshold as Team 1 (`configs/perception.yaml` `privacy`), so training poses match what the
   pipeline produces. It runs on the actor's MEVA ground-truth box in each manifest frame (P2's
   `meva_windows_v0.jsonl`, 10 fps). Only keypoints and boxes are saved (`.npz`), never pixels.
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
  (predicting the majority class gives macro-F1 ≈ 0.07 for 6 classes), per-class accuracy, a
  confusion matrix, and two failure cases.
- **Reported rows:** 3 seeds; test scored once, after selection on val.

## Decisions for Hanan (consequential, open)
1. **Window length.** 86 % of train activities are shorter than 3.1 s (median 0.67 s for pick_up).
   MEVA actor tracks are per activity, so there may be no keypoints in the padded part of the window.
   Keep 32 × 10 fps, or shorten it, **after** P1.0 section C reports `model_window_boxed_points`.
2. **Window position.** `dataset.PoseSample.window` places the window from the saved frame span
   (P2's span padded to ≥ 3.2 s), not from `activity_span`, which `pose_extract` doesn't save. For
   short activities P2 pads symmetrically, so the activity ends up centred; at video edges it
   doesn't. Option: also save `activity_span` in the `.npz` (small change to old code).
3. **Test evaluation.** `train.py` scores `test` in every run that has test poses. Development runs
   should leave test poses out, or get a `--no-test` flag (small change). Recommended: no test
   poses until the golden-overlap question (below) is settled.
4. **Extraction memory.** `pose_extract.extract` keeps every wanted 1080p frame of a video in RAM
   before running pose. That is fine for the pilot, but in the full run a busy 5-min video could
   need many GB. Fix before the full run: process rows as frames stream past. Same outputs, tested
   against the current version.

## Blocked by teammates
- **Golden overlap:** all 101 golden clips are in P2's test split (95 % of test rows). Mariam and
  Nour have to decide before any test number is produced.
- P2's MViTv2-S and Qwen3-VL probabilities on the same IDs, for fusion and the comparison table.
- The split is provisional (v0); a re-split means re-running extraction on the changed IDs only.

## Compute (estimates, to be replaced by pilot measurements)
- **Extraction:** about 20k windows × ~33 frames, pose only on boxed frames. Estimated a few hours
  on Colab, mostly video decoding from Drive; it resumes after a disconnect (existing `.npz` are
  skipped).
- **Training:** about 14k windows, small model; estimated well under 1 GPU-hour per seed on a T4.
- **Fusion:** CPU, seconds.
