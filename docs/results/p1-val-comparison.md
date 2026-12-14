# P1 vs P2 on validation, and the frozen fusion weight (2026-12-13)

**Validation only.** No test file was read for this document. (The frozen weight was later scored once on
the held-out test, 2026-12-14, in P1's independent mode: `p1-final-results.md` §4b.)
Rule 1 of that decision (the fusion weight chosen on val and committed) is now met by
`frozen_fusion_weights` in `configs/actions/p1_final.yaml`.

Command (logic in `behavior/actions/val_compare.py`):

```bash
uv run --extra behavior python -m behavior.actions.val_compare \
  --manifest $DATA_ROOT/manifests/meva_windows_v2.jsonl \
  --study $DATA_ROOT/runs/study-v2/rtmpose-m-v2 \
  --p2 mvitv2_s=$DATA_ROOT/runs/p2-rgb-actions-mariam --out OUT --figures
```

## Inputs and checks

| Input | Source | Check |
|---|---|---|
| Keypoint model | ST-GCN W32 base, seeds 0–2 (`val_probs.npz` of the frozen runs, commit db6824c) | val macro-F1 recomputed: 0.7217 / 0.7271 / 0.7218, the same values as `metrics.json` |
| RGB model | P2's MViTv2-S, Team 1 head blur, seed 0, best epoch 7 of 8; Drive folder `p2-rgb-actions-mariam` (shared 2026-12-13: `val_probs.npz`, `metrics.json`, `history.csv`, `best.pt`) | val macro-F1 recomputed: **0.8398**, as in her `metrics.json` |
| Manifest | `meva_windows_v2.jsonl` | sha256 `69ff8212…`, the value pinned in `configs/actions/data_gate.yaml` |
| Alignment | matched by `sample_id` | 5,120 / 5,120 val windows in both files; the true label agrees on every window; same 8 classes in the same order. Her `n_train` (22,319) is 3 above ours (22,316) because we drop the 3 train windows with no skeleton; val is identical |

**Gaps in P2's delivery, which limit what can be reported:**
- No commit hash in her `metrics.json` (AGENTS rule 7 asks for one).
- One seed.
- No `test_probs.npz`.
- No Qwen3-VL results, no blur or data-size ablation, no per-person RGB scores on tracks.

## Results (val, 5,120 windows, 265 clips)

Keypoint and fusion rows are the mean ± SD over the three W32 seeds. Intervals are 95 %
clip-bootstrap intervals (2,000 resamples, seed 0), shown for seed 0.

| Model | Pixels seen | Macro-F1 | 95 % CI (s0) | Accuracy |
|---|---|---|---|---|
| Keypoint (ST-GCN W32, from scratch) | none | 0.7235 ± 0.0031 | 0.683–0.743 | 0.7337 |
| RGB (MViTv2-S, Kinetics, head-blurred clips) | blurred RGB | 0.8398 (1 seed) | 0.816–0.853 | 0.8713 |
| Late fusion, keypoint weight 0.5, out-of-fold | blurred RGB | **0.8574 ± 0.0012** | 0.828–0.872 | 0.8841 |
| Qwen3-VL (zero-shot) | blurred RGB | not delivered | | |

- **Privacy cost (C3), RGB − keypoint:** +0.118 macro-F1 (seed 0, paired clip bootstrap 0.102–0.141).
  The other seeds give +0.113 and +0.118. Each interval excludes 0.
- **Fusion − RGB:** +0.017 (0.007–0.026; seeds 1, 2: +0.019, +0.016). Each interval excludes 0.
  The keypoint stream adds information the RGB model lacks.
- **Fusion weight:**
  - The keypoint weight that maximises val macro-F1 is **0.5** for every seed (grid 0–1, step 0.05).
  - The curve peaks there: 0.8530 at 0.45, 0.8573 at 0.5, 0.8446 at 0.55, for seed 0.
  - Each of the five clip folds picks 0.5 when the weight is chosen on the other four folds. So
    the in-sample and out-of-fold fused scores are equal, and the val-chosen weight carries no
    visible optimism.

### Per class (val recall, mean of 3 seeds)

| Class | Keypoint | RGB | Fusion |
|---|---|---|---|
| pick_up | 0.715 | 0.867 | 0.872 |
| put_down | 0.711 | 0.784 | 0.809 |
| carry | 0.667 | 0.692 | 0.707 |
| transfer | **0.693** | 0.644 | **0.719** |
| enter | 0.689 | 0.952 | 0.954 |
| exit | 0.798 | 0.949 | 0.954 |
| sit_down | 0.787 | 0.902 | 0.919 |
| stand_up | 0.793 | 0.892 | 0.911 |

- **Transfer** (a two-person interaction) is the one class where the keypoint model beats RGB.
- **Enter/exit** show the largest RGB advantage (+0.26 / +0.15). Door and scene context is
  visible to RGB but not in a skeleton.

### By person height (B1; bins fixed on train before results)

| Box height | n | Keypoint | RGB | Fusion |
|---|---|---|---|---|
| < 50 px | 611 | 0.239 | 0.603 | 0.608 |
| 50–100 px | 757 | 0.640 | 0.782 | 0.812 |
| 100–200 px | 2,050 | 0.766 | 0.853 | 0.871 |
| ≥ 200 px | 1,702 | 0.782 | 0.861 | 0.874 |

The privacy gap is mostly a small-person effect:
- under 50 px: 0.36;
- 200 px and over: 0.08.

Pose estimation on people under 50 px is the bottleneck, as the design doc expected.

By site (keypoint mean / RGB):

| Site | n | Keypoint | RGB |
|---|---|---|---|
| school | 4,026 | 0.724 | 0.852 |
| bus | 577 | 0.727 | 0.772 |
| hospital | 408 | 0.588 | 0.715 |
| admin | 109 | 0.460 | 0.851 |

### Figures (val; files outside git, see `figures/README.md`)

- `val_models_macro_f1.png`: macro-F1 per model and seed, with clip-bootstrap intervals.
- `val_models_per_class.png`
- `val_models_by_height.png`

## Caveats

- All numbers are val. The RGB model's epoch was picked on val (best of 8, here the last), so
  its val score is slightly optimistic. The keypoint checkpoints were picked the same way.
- One RGB seed: the RGB row has no seed spread.
- The fused rows use the RGB model's single seed with each keypoint seed.
- Test results, the four-model table on test, and test per class and per height wait for:
  decision 0010 to be accepted; P2's `test_probs.npz`; and her Qwen3-VL run.
