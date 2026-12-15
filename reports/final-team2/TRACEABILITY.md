# Numerical traceability: every number in `main.tex` → its source

Paths are relative to the course repository (`Privacy-Preserving-Intelligent-Video-Analytics`) unless marked
*Drive* or *Team 1 report*. "Recomputed" means P1 recomputed it from saved predictions with committed code.
Checked 2026-12-14 against the files listed.

## Team 2 actions (Sec. 4.2–4.3, Tables 1–3, Figs. 2, 5)

| Number(s) in the report | Source | Check |
|---|---|---|
| Split counts 22,319 / 5,120 (265 clips) / 5,463 (200 clips); manifest `69ff8212`; 6,616 actor fixes | `docs/results/p1-final-results.md` §2; `docs/results/p2-mvit-actions.md` (Data) | consistent in both |
| Transfer has 815 training windows | `p2-mvit-actions.md` (What the errors say) | — |
| ST-GCN architecture, strides, kernel 9, dropout, 60 ep, lr 1e-3, wd 5e-4, batch 64, flip 0.5, scale ±10 % | `configs/actions/stgcn_pose.yaml`; `behavior/actions/stgcn.py`, `graph.py`, `windows.py::encode` | read from code |
| Best epochs 36, 33, 54 | `p1-final-results.md` §3 | — |
| Val keypoint 0.724 ± 0.003, CI 0.683–0.743, acc 0.734 | `p1-final-results.md` §4; `outputs/p1-final/p1_final_numbers.json` | recomputed (0.7217/0.7271/0.7218) |
| Val RGB 0.840 (0.816–0.853), acc 0.871 | same | recomputed 0.8398 |
| Val fusion 0.857 ± 0.001, acc 0.884 | same | recomputed (0.8573/0.8586/0.8562) |
| Test keypoint 0.704 ± 0.009 (0.707/0.711/0.694), CI s0 0.674–0.735, acc 0.717 | `outputs/p1-test-report/p1_test_numbers.json` (`models.keypoint`) | JSON values 0.7041, SD 0.0092 |
| Test RGB 0.853 (0.839–0.864), acc 0.873 | same (`models.mvitv2_s`) | 0.8527 |
| Test fusion 0.870 ± 0.004, CI s0 0.859–0.886, acc 0.884 | same (`models.fused`) | 0.8700, SD 0.0042 |
| Paired: RGB−kp val +0.118 (0.102–0.141), mean +0.116; test +0.145 (0.121–0.177), mean +0.149 | `p1_test_numbers.json` `paired.mvitv2_s_minus_keypoint` | 0.1181/0.1163; 0.1454/0.1485 |
| Paired: fusion−RGB +0.017 both splits; test s0 +0.021 (0.013–0.028); smallest lower bound 0.003 | `paired.fused_minus_mvitv2_s` | 0.0175 / 0.0173; s2 lower 0.0028 |
| Paired: fusion−kp test +0.166 | `paired.fused_minus_keypoint` | mean 0.166 |
| Matched subsets (val/test): kp 0.725 ± 0.010 / 0.744 ± 0.024; RGB 0.860 / 0.849; fusion 0.874 ± 0.005 / 0.888 ± 0.004; Qwen 0.264 / 0.260; CIs and accuracies | `p1-final-results.md` §4 and §4b; `outputs/p1-independent/20261214-075550/qwen_subset_compare_test.json`; `outputs/p1-qwen-subset/` | Qwen val reproduces P2's 0.2643 |
| Qwen − kp test −0.493 (−0.558 to −0.429) | `p1_test_numbers.json` `qwen_subset_test.paired` | — |
| Per-class test F1 (Table 2) | `p1_test_numbers.json` `models.*.test_per_class_f1` (= `p1-final-results.md` §4b) | supports from confusion rows: 940/814/457/181/1150/1108/428/385 = 5,463 |
| 227 of 1,150 enter → exit (keypoint s0); RGB 60 | `test_compare.json` confusion (seed 0) | read from matrix |
| By height test kp 0.327/0.708/0.706/0.759; RGB 0.757/0.855/0.834/0.859; fusion 0.732/0.869/0.855/0.881; n 899/1339/1369/1856 | `p1_test_numbers.json` `test_by_height` | Fig. 2b drawn from it |
| By height val (dashed lines, Fig. 2b) | `p1-final-results.md` §4 (person size) | typed into `scripts/make_figures.py` |
| Bus-station gap 0.705 vs 0.829 | `p1-final-results.md` §4b (by site) | — |
| 99 clips outside golden list: kp 0.634, RGB 0.848, fusion 0.871 | `p1-final-results.md` §4b (sensitivity) | — |
| Transfer keypoint 0.650 → 0.567 | `p1_test_numbers.json` per-class val/test | — |
| Test − val: kp −0.019, RGB/fusion +0.013 | `p1_test_numbers.json` `test_minus_val` | −0.0194 / +0.0129 / +0.0126 |
| Below 50 px fusion 0.025 below RGB | 0.757 − 0.732 | arithmetic |
| Window study W8 0.608 ± 0.002 … W32 0.724 ± 0.003 | `p1-final-results.md` §3 | — |
| Shortcut probe 0.399; posed-point rule 0.276 | `p1-final-results.md` §4 (annotation shortcut); `docs/results/p1-thinning-study-v2.md` | — |
| Track shift 0.740 → 0.502, CI of drop 0.070–0.369; 46 of 110 windows untracked; recall 60 %, 0.34 under 50 px | `p1-final-results.md` §5; `docs/results/p1-real-data-validation.md` | — |
| Blur ablation 0.863 → 0.837 (4 ep); data size 0.800 (0.773–0.815) | `p2-mvit-actions.md`; `p1-final-results.md` §4a | 0.8001 recomputed |
| MViTv2-S hyperparameters, ~65 min/epoch, 4/6 test hours border a train hour | `p2-mvit-actions.md` (Setup, Limitations) | — |
| Fusion weight 0.5 in every fold and seed, commit `a01e56c`; test run `c4ac74a`, max |Δp| 0 | `p1-final-results.md` §4, §4b; `p1_test_numbers.json` `run` | — |
| Seed SD vs CI width (≈0.06) | `p1-final-results.md` §4 | — |

## Team 2 ownership (Sec. 4.4, Table 4) — P3

| Number(s) | Source |
|---|---|
| 13 inputs (7 + 6), feature names | `behavior/ownership/pair_inputs.py` (`BASE`, `EXTRA`); `docs/results/team2-ownership.md` §1 |
| 15,629 episodes, 1,000 synthetic scenes, lr 0.002, 15 epochs, seed 0 | `team2-ownership.md` §1 |
| MEVA agreement (val) and synthetic test owner/state/time, all rows of Table 4 | `team2-ownership.md` §2 (val agreement), §3 (test) |
| Hand-offs: 96 transfers; 675 raised, F1 0.21; switch hold 203, F1 0.43 vs 0.38; agreement 58.6 % | `team2-ownership.md` §5–6 |

## Events (Sec. 3.6, 4.5, Table 5, Table 6)

| Number(s) | Source |
|---|---|
| Indicator thresholds (2 m / 3 m / 10 s / 0.3 m / 0.5 s / 3 s / 0.5 m / 1 s / 60 s / 30 % contact / 2 s action window / 1 s, 3 s gaps) | `configs/indicators.yaml` |
| Synthetic: 160 scenes, micro-F1 0.839 / 0.842 | `docs/results/p1-traceability.md` (D1–D4 row; commit `096f171`) |
| D5: rules 0/5/11, transformer 0/17/11; ≤23 % box coverage for 9 of 11 | `docs/results/p1-golden-events.md` §2 |
| D6: rules 1/70/10 (P 0.014, R 0.091, F1 0.024), transformer 0/170/11; per type (Table 6); start error 0.1 s | `outputs/p1-golden-events-d6/analysis.json` (`d6.*.micro`, `per_type`); `p1-golden-events.md` §3 |
| 95–100 % object coverage in labelled intervals | `p1-golden-events.md` §3; former figure `p1_golden_d6.png` |
| RGB-fused: identical events | `p1-golden-events.md` §3.4; `outputs/p1-golden-events-d6-rgb/` |
| Val Team 1 tracks: theft found, 6 hand-offs missed | `p1-final-results.md` §6 |
| 21 of 22 D5 false positives on `other` objects | `p1-golden-events.md` §2 |
| Evidence put_down 0.012 → 0.43 | `p1-final-results.md` §6a |
| Throughput 15× / 22× / 203×, 6.7 ms/frame, 3,004 frames; RGB 2.7 s/window on CPU | `p1-final-results.md` §6, §6a; `outputs/p1-throughput/` |
| Golden labels 11 (5/4/1/1), one annotator | `p1-golden-events.md` §1 |

## Team 1 numbers quoted (Sec. 3.1, 4.5, 5) — not Team 2's results

| Number | Source |
|---|---|
| mAP 0.437 → 0.521; 7.5 % heads visible; person IDF1 91.6, bag 74.3; DINOv2 beats OSNet; 3.6–3.8 frames/s | Team 1 report, `reports/final-team1/main.tex` (origin/main `8c3f7a9`), abstract and Sec. 4.3 |

## Figures

| Figure | Generated by | From |
|---|---|---|
| Fig. 1 architecture | TikZ in `main.tex` | implementation (`behavior/run.py`, `serving/pipeline/run.py`) |
| Fig. 2 `figures/fig_actions.pdf` | `scripts/make_figures.py` | `outputs/p1-test-report/p1_test_numbers.json` (+ val height rows above) |
| Fig. 3 `figures/fig_confusion.pdf` | `scripts/make_figures.py` | `outputs/p1-independent/20261214-075550/test_compare.json` (seed 0, shared windows) |
