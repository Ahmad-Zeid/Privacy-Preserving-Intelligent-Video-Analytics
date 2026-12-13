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
baseline, the clean window study as preliminary val results (2026-12-07). Open: window length
(D-W4, D-W5). Each consequential decision below separates **[lit]** what a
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
- [W16] Wang et al., Temporal Segment Networks: Towards Good Practices for Deep Action
  Recognition, *ECCV* 2016. doi:10.1007/978-3-319-46484-8_2
- [L18] Li, Li & Vasconcelos, RESOUND: Towards Action Recognition without Representation Bias,
  *ECCV* 2018.
- [LV19] Li & Vasconcelos, REPAIR: Removing Representation Bias by Dataset Resampling, *CVPR* 2019.
- [S20] Sagawa et al., Distributionally Robust Neural Networks for Group Shifts: On the Importance
  of Regularization for Worst-Case Generalization, *ICLR* 2020.
- [B21] Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks, *MLSys* 2021.
- [BF84] Breiman, Friedman, Olshen & Stone, *Classification and Regression Trees*, Wadsworth 1984
  (one-standard-error rule, ch. 3).
- [H09] Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., Springer
  2009, §7.10 (cross-validation and the one-standard-error rule).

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

**Window study, preliminary result (approved 2026-12-07; val, seed 0, `runs/window-study-r2`).**
**Superseded (audit 2026-12-08, C1):** trained on split v1, where 20 % of the actor boxes are
objects; kept for the record, not reported. The design below stays; the numbers are recomputed on v2.
Val macro-F1 `original` / `central_k` / `freeze`, count-only baseline: W8 0.566 / 0.566 / 0.155,
0.144; W16 0.658 / 0.342 / 0.178, 0.199; W32 0.684 / 0.336 / 0.199, 0.277. Under `central_k` the
W16/W32 models lose carry (0.012 / 0.002) and transfer (0.0) while pick_up, put_down, sit_down
and stand_up hold; the W8 model, trained on 8 points, keeps carry 0.435 and transfer 0.617. W32 by
person height: < 50 px 0.31, 50–100 0.62, 100–200 0.74, ≥ 200 px 0.78 macro-F1. Read with D-W3's
rule: the count (fill-pattern) reliance of the long-window models is suggested, not proven; one
seed, so the 0.026 gap between W32 and W16 is not yet interpretable. The window is not chosen
from these numbers (D-W5).

**D-W4. Temporal thinning: a training-only intervention against the fill-pattern cue.**
- [lit] [G20]: a shortcut is removed by changing what the training data rewards, then checked
  out of distribution. [L18] define the representation bias of a dataset as how well a classifier
  on one representation alone does above chance, and [LV19] reduce it by changing the training
  distribution (resampling) so that the biased representation predicts the label less well.
- Our representation is the fill pattern of a window (which grid points are posed): count, span,
  start, gaps. Its bias is measured exactly as in [L18], with the plug-in rule "most frequent
  train label per pattern" scored on val (`thinning.pattern_screen`); for W32 the count alone
  gives 0.277 macro-F1 (chance 0.125).
- Intervention [hyp]: with probability p = 0.5, independent of the label, a training window keeps
  m ~ U{8..W} of its posed points (W = window length); the rest are emptied as MEVA leaves
  unboxed frames. Two forms: **crop**, m consecutive posed points (random temporal cropping:
  count and span shrink together, local motion at native tempo, no gaps); **stride**, one random
  point per equal segment ([D22]'s uniform sampling, in the spirit of [W16]'s sparse sampling:
  span and coarse global motion kept, regular gaps). p = 0.5 keeps half of the training windows
  as they are, so the model still sees long, full windows (motion is not removed everywhere).
- Why not deterministic or class-aware: the transform only shortens windows; short activities
  cannot be lengthened without context MEVA does not have, so the cue can be reduced, not
  removed. A label-dependent rule would itself be a label leak.
- **No new artifact (pre-registered gate, before training):** a variant is trained only if, at
  every window length, the pattern-only rule is not better with thinning than without (count;
  count + span; full pattern), and "has a gap" alone does not become predictive
  (`screen_verdict`, tolerance 0.01 for the randomness of one draw per window). Stride thinning
  creates gaps only in windows longer than m, i.e. mostly long activities, so it is expected to
  fail this gate; it is screened, not assumed.
- Deployment compatibility: thinning changes training only. Evaluation windows, `build_window`
  and `predict.py` are untouched, so continuous deployment tracks are processed exactly as for
  the baselines (unlike D-W2's resampling, which needs activity boundaries).
- Identical evaluation: every model (baselines included) is scored on the same val windows under
  `original`, `central_k`, `freeze` and **`pad_full`**: each empty grid point gets the nearest
  posed frame, so every window is full, as on a continuous track, with the activity's motion
  unchanged. No model trains on `pad_full`. Also reported: accuracy on the val windows that are
  really full in MEVA (only long classes have them), per class, and per person-size bin for every
  condition. Without thinning the training draws no extra random number, so the baselines train
  bit-identically for a given seed (tested).
- **Pre-flight checks (`thinning_checks.py`, `hz-thinning-checks.ipynb`; before any training):**
  (1) same data as the seed-0 baselines: pose-copy content fingerprint, dataset fingerprint
  (sample id, split, label) and sizes equal the stored ones; (2) same preprocessing, architecture
  and evaluation: each seed-0 baseline checkpoint loads strictly into the current model and its
  re-scoring reproduces the stored `original`, `central_k` and `freeze` results exactly (macro-F1
  and confusion matrix); (3) per class, on the real training windows, posed count and span
  (mean, p10/p50/p90) before and after thinning, share of windows altered, share of posed points
  removed and share with gaps (`thinning.distortion_report`), plus the artifact screen. A variant
  is approved only if it adds no gaps in any class and passes the screen at every window length.
  Thinning only shortens, so long classes are altered more by design; that is the intended
  effect on the cue (class-wise median counts move closer), not a new artifact. The study trains
  only the approved plan, and only on the commit the checks ran on (`approved_plan`).
- Interruptions: each run (window × variant × seed) resumes on its own: `last.pt` resumes
  training to the same result (tested with and without thinning), `best.pt`, `metrics.json` and
  study files are written atomically, a finished run is only re-scored, a finished study is read
  back, and a run whose saved config differs from the plan is refused.
- Limits: `pad_full` holds the person still before and after the activity; a real track shows
  walking or standing, so it is a proxy for deployment, not a copy. Crop-trained models see
  short crops in training, so `central_k` is less out of distribution for them (the ROAR caveat
  of [H19]); their shortcut sensitivity is read from `pad_full`, the count-rule agreement and the
  `freeze` gap (motion still used) rather than from `central_k` alone.

**D-W5. Seeds and the window choice (pre-registered 2026-12-07, before any thinned model;
revised the same day, before any training, from a worst-case rule).**
- [lit] [B21]: seed-to-seed variance can be as large as the differences between methods, so
  comparisons need several runs. Every configuration gets seeds 0, 1, 2; results are mean ± SD,
  and each variant is compared with its baseline at the same seed (same initialisation and batch
  order; thinning draws from the per-sample generator, not torch's), reported as paired
  differences.
- Rule (`window_study.select_config`): (1) **realistic performance decides**: mean over seeds of
  val macro-F1 on the `original` windows; every configuration (window length × thinning) within
  one standard error of the best is kept. (2) Only among those, `pad_full` (the deployment proxy)
  breaks the tie, with the same margin. (3) Remaining ties go to the simpler configuration:
  shorter window (less latency, less exposure to the fill cue), then no thinning. `central_k` and
  `freeze` are reported as diagnostics and never select.
- [lit] [BF84], [H09] §7.10: the one-standard-error rule picks the simplest model whose estimated
  error is within one standard error of the best, because differences smaller than the
  estimate's own noise are not evidence. The SE of a mean over seeds is SD/√n, the noise of the
  quantity being compared; an SD margin would describe single runs and treat up to √3 ≈ 1.7 SE as
  ties. We use the best configuration's SE, as [H09] do.
- Why not the worst case [S20] (the first version of this rule): [S20] evaluate worst-group
  accuracy over real subpopulations of the data. Our probes are synthetic interventions:
  `central_k` also removes real motion, and `pad_full` is an imperfect proxy (D-W4). A worst case
  over them would let an artificial condition outweigh a real recognition difference, so the
  probes now act only inside the margin of the realistic metric. Real subgroups (classes, person
  size, really full windows) are reported, not optimised.
- Limits: with three seeds the SE is itself imprecise, and seeds do not capture the variance of
  the val sample [B21]; the one-SE margin is a convention, not a test. The choice is made on val;
  test is scored once, after it (`--eval-test`).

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

## Result of D-W5 (2026-12-11)
W32 base selected on val (0.7235 ± 0.0031, 3 seeds) and frozen (`configs/actions/p1_final.yaml`).
The study ran the staged plan of the audit (§5: screening with seeds 0–1, seed 2 only for
configurations within 2 pooled SE), which supersedes the "every configuration gets seeds 0, 1, 2"
wording above; only W32 base reached the final stage. Numbers, the full-window degradation, the
crop trade-off and person size: [p1-thinning-study-v2.md](p1-thinning-study-v2.md).
