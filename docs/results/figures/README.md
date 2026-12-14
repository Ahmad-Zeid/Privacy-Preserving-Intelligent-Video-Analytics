# P1 research figures (kept out of git in this repository)

This repository's CI blocks every `.png` and decision 0003 keeps generated outputs out of git, so
the four P1 charts are not committed here. A narrow exception would need both teams (CI is
`/.github/`, owned by @Ahmad-Zeid; root rules are joint); the team2 repository carries it as its
decision 0012. The files stay in this folder on disk (ignored by git) and are kept in:

- personal Drive: `results/p1-figures/` (uploaded 2026-12-11, byte-identical copies)
- local reporting folder: `outputs/p1-figures/`

| File | Generator | Data (val only) | Shows |
|---|---|---|---|
| `p1_fig1_configurations.png` | `behavior/actions/study_report.py` `figures` | `runs/study-v2/rtmpose-m-v2/W*-s*/study_v2.json` | every configuration, annotated vs full windows, each seed and the mean |
| `p1_fig2_full_windows_per_class.png` | same | same | W32 base per-class accuracy, annotated vs full windows (mean ± SD) |
| `p1_fig3_person_height.png` | same | same | W32 base macro-F1 per person-height bin, with n |
| `p1_fig4_crop_tradeoff.png` | same | same | crop − base per condition, paired by seed |

SHA-256 of the reported versions (200 dpi, matplotlib 3.11.2):

| File | SHA-256 |
|---|---|
| `p1_fig1_configurations.png` | `cf18cf4951948c498f15d3c1feaf224d751cf5bfec8142cf146dcf6f3d704fa2` |
| `p1_fig2_full_windows_per_class.png` | `a01808230968e24e0c970e7673a5c7d4b96c2b8eef1b0911f284b6ceb2ae2737` |
| `p1_fig3_person_height.png` | `2cede751713e3ae093ae71caf868d37f0e816723041f41786942fb39792a1c1a` |
| `p1_fig4_crop_tradeoff.png` | `8fefdebcdbabe1a6c05275c97b28ab64d0be53c1c404a36e167a0d59c9fd0d61` |

Added 2026-12-13 (val only; `docs/results/p1-val-comparison.md`, `p1-real-data-validation.md`):

| File | Generator | Data | Shows |
|---|---|---|---|
| `val_models_macro_f1.png` | `behavior/actions/val_compare.py` `figures` | `val_probs.npz` of W32-s{0,1,2} and P2's MViTv2-S | val macro-F1 of keypoint, RGB and out-of-fold fusion per seed, 95 % clip-bootstrap intervals |
| `val_models_per_class.png` | same | same | per-class val recall of the three models (mean of 3 seeds) |
| `val_models_by_height.png` | same | same | val macro-F1 per person-height bin, keypoint vs RGB |
| `detector_box_shift.png` | `evaluation/team2/track_shift.py` `figures` | Team 1 tracks 20261212-133f92b, 9 val clips; W32-s0 | W32-s0 macro-F1 on the same windows from MEVA boxes vs Team 1 tracks |
| `team1_person_recall_by_height.png` | same | Team 1 tracks vs MEVA `geom.yml`, 9 val clips | person recall per box-height bin |

| File | SHA-256 |
|---|---|
| `val_models_macro_f1.png` | `808e236513062c1d18516c80b2c9e8ae2f873b078caa978f76e5a28c12dedd30` |
| `val_models_per_class.png` | `d263fcc87835007c2189487a436c0b4968758b40a9344ff03401b123eec998e8` |
| `val_models_by_height.png` | `95a79d432914f4ef452147f6cfd532525cc748c7dd05ac6e335121a9fe6cbb06` |
| `detector_box_shift.png` | `f5fba013d6bdf2ea314056e70af6429ce7acc7f370008adeb3ee462e9f10c9e4` |
| `team1_person_recall_by_height.png` | `66a2e1f861d72bd5fdb2434c184a351940bb9f36610e8830bb8eeda11ba83e51` |


Added 2026-12-13, final report (`docs/results/p1-final-results.md`), generator `evaluation/team2/p1_final_figures.py` (numbers in `p1_final_numbers.json`):

| File | Shows | Data |
|---|---|---|
| `p1_val_confusion_matrices.png` | val confusion matrices, row-normalised: keypoint (mean of 3 seeds), RGB, fusion | val probabilities of W32-s{0,1,2} and P2's MViTv2-S |
| `p1_fusion_weight_sensitivity.png` | val macro-F1 vs fusion weight per seed, RGB alone, frozen w = 0.5 | same |
| `p1_golden_d5.png` | golden D5 on MEVA boxes: object coverage per labelled event; TP/FP per type | golden event clips (held out), `golden_eval.json` |
| `p1_golden_d6.png` | golden D6 on Team 1's tracks: object-box presence per labelled event; false positives per indicator D5 → D6, TP labelled | golden event clips (held out), `p1-golden-events-d6/golden_eval.json`, `analysis.json` |
| `p1_throughput.png` | Team 2 stage speed vs real time (log scale) | `p1-throughput/throughput.json`, G331 val clip |
| `p1_system_architecture.png` | the integrated pipeline (diagram drawn by code) | — |
| `p2_data_size_ablation.png` | P2's MViTv2-S with 35 % vs 100 % of train at 4 epochs: learning curves, final val macro-F1 with clip intervals (8-epoch model as reference) | val (P2's runs) |

| File | SHA-256 |
|---|---|
| `p1_val_confusion_matrices.png` | `b1f677e5905964f56ef2cca70a0e13fd932363b68ef57e34c318e2e0795e44c3` |
| `p1_fusion_weight_sensitivity.png` | `791cf44252dbf30e7d532acff1ee8cc9de119e40724e571ed9b75846f3cb1297` |
| `p1_golden_d5.png` | `f0d3be32818f437a90c94871c65e18de13232638cd9c2cb69feee682e2ccc088` |
| `p1_golden_d6.png` | `8697b0486fddd222b6247252602e54586df7cfc4f7bd1f48fcaafc063e991b23` |
| `p1_throughput.png` | `d6c3d9a6317214ee765c5c1776c14476b1c83b5905c627ab8fbc41a31f3b4853` |
| `p1_system_architecture.png` | `8e7b186f243e5f900cc454594dc9ec50681f42c98470b7a94a3223cf7e622b58` |
| `p2_data_size_ablation.png` | `937ebf812bd3e9abdcf67b4f19cf54133d5092615db5e19b271204263feac575` |

Regenerate (seconds, CPU) from a local copy of the study's run folders on Drive:

```bash
uv run --extra behavior python -c "from behavior.actions.study_report import figures; figures('<study copy>', 'docs/results/figures')"
```

`p2_data_size_ablation.png`: `uv run --extra behavior python -m evaluation.team2.p2_data_size --root <DATA_ROOT copy> --out OUT --figure` (P2's `35pct-4ep` and final run folders; see `p1-final-results.md` §4a).

`p1_golden_d6.png`: `uv run --extra behavior python -m evaluation.team2.golden_d6_analysis --d6 outputs/p1-golden-events-d6 --d5 outputs/p1-golden-events --truth team2_golden_events.jsonl --tracks <Drive>/tracks/team1-golden --out outputs/p1-golden-events-d6/analysis.json --figure docs/results/figures/p1_golden_d6.png` (see `p1-golden-events.md` §3).
