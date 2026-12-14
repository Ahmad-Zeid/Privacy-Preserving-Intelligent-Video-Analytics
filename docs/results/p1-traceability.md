# P1 requirements traceability (Team 2, @HananZ29)

Living document, updated at every stage. Sources:
- **WP** = *Team 2 Work Plan* (Nov 26, 2026), pages 1–8.
- **SC** = *Privacy-Preserving Intelligent Video Analytics: Scope and Team Split*, pages 1–3.

Repo rules in `AGENTS.md`, `CONTRIBUTING.md` and `behavior/AGENTS.md` apply to every row.

Status values:
- **not started**
- **in progress**
- **implemented (synthetic tests only)**
- **pilot run**: a subset of the data, not reportable
- **full run**: the whole split, one seed
- **reported**: final seeds, test split
- **blocked**

## Current status (2026-12-14; supersedes the 2026-12-12 table and the per-row Status column below)

"Real" = run on MEVA data with results on disk / Drive; "synthetic" = code and CPU tests only.
Test scored once on 2026-12-14 in P1's independent mode (Kaggle `final-eval-independent`, `c4ac74a`, run `20261214-075550`; `p1-final-results.md` §4b). Decision 0010 is still Proposed (approved by P1 and P2; P3, golden owner and Team 1 pending), so the test numbers are official only once it is accepted.
Its rule 1 (fusion weight frozen on val and committed) is **met** since a01e56c.

| ID | Real evidence | Not done / synthetic only | Waiting on |
|---|---|---|---|
| A1 pose extraction | train + val, 27,436 windows; Team 1's tracks carry RTMPose-m body7 keypoints on 100 % of person boxes (same model, input size and threshold as P1) | test poses: 5,463 / 5,463 extracted and verified against manifest v2 (Kaggle `20261213-194447`, commit `854f733`) | — |
| A2 same pose model as Team 1 | settings identical (`run.json` of Team 1 run 133f92b); detector-box shift measured: W32-s0 macro-F1 0.740 → 0.502 on 64 paired val windows (drop 0.238, CI 0.070–0.369), 0.650 → 0.387 over all 110 (`p1-real-data-validation.md` §3) | — | — |
| A3 keypoint model | W32 base frozen, 3 seeds, val 0.7235 ± 0.0031 | — | — |
| A6 test macro-F1, per class | **test, once:** keypoint W32 0.704 ± 0.009 (3 seeds; 0.707 / 0.711 / 0.694, clip CIs ≈ ±0.03), per class, confusions, size, site, golden overlap; val re-check exact (0.0), 5,463 / 5,463 windows, 0 dropped; every number recomputed from `test_probs.npz` (`p1_test_report.py`) | official status (independent run) | decision 0010 acceptance |
| A7 / C2 model table | val: keypoint 0.7235 ± 0.0031, MViTv2-S (blurred) 0.8398, fusion 0.8574 ± 0.0012 out-of-fold, all on the same 5,120 windows (`p1-val-comparison.md`). **Test** (same 5,463 windows): keypoint 0.704, RGB 0.853, fusion 0.870 ± 0.004. Qwen sample (400 windows) val / test: fusion 0.874 / 0.888, RGB 0.860 / 0.849, keypoint 0.725 / 0.744, Qwen3-VL 0.264 / 0.260 | — | — |
| A8 three seeds | val and test for every seed (test SD 0.0092) | — | — |
| B1 person size | val per bin for keypoint and RGB: < 50 px 0.239 vs 0.603 … ≥ 200 px 0.782 vs 0.861. **Test:** < 50 px 0.327 / 0.757 / fusion 0.732 … ≥ 200 px 0.759 / 0.859 / 0.881; Team 1 person recall by height (0.34 under 50 px) | — | — |
| C1 late fusion | **weight frozen: 0.5 per seed** (val; same in all 5 clip folds); fusion − RGB +0.017 val (CI 0.007–0.026) and +0.017 test (mean; every seed's CI excludes 0); below 50 px fusion is 0.025 under RGB on test (negative); per-person RGB adapter `rgb_runtime.py`, parity 22/22 on val | — | — |
| C3 privacy gap | RGB − keypoint: val +0.118 (paired CI 0.102–0.141), test +0.145 (0.121–0.177, s0; mean over seeds +0.149); test +0.43 under 50 px, +0.10 at ≥ 200 px | — | — |
| Blur / data-size ablation | P2 on split v2: no blur 0.863 vs blur 0.837 (4 epochs, reported). Data size (P2's `35pct-4ep`, checked by `p2_data_size.py`): 35 % 0.800 (0.773–0.815) vs 100 % 0.837 at 4 epochs, Δ −0.037, one seed each | paired interval for the data-size Δ (100 % 4-epoch predictions not shared) | — |
| D1–D4 event engine | ran end to end on Team 1's real tracks (9 val clips × 2 ownership models) with W32 scores in every event's evidence, no fallback, outputs contract-valid; 4 of 7 indicators fire on real data | zone indicators only synthetic (no MEVA zone files) | zone files for the demo cameras |
| Golden event labels | P2 delivered 11 events on the 8 golden event clips (2026-12-13); audit: 0 errors, abandoned ⊂ unattended, G436 handoff and G330 taking corroborated by MEVA; 4 items for review (`p1-golden-events.md` §1) | zone indicators unlabeled (no zone files) | review: G508 borderline row |
| D5 rules on GT | P3: 265 val clips, handoff F1 rules 0.38 / transformer 0.435. **Golden (held out, `b4f53fe`, once):** on MEVA's boxes 0 / 11 golden events, FP 17 (transformer) / 5 (rules); 9 / 11 events cannot be evaluated there (object boxed ≤ 23 % of the interval); 21 / 22 FPs are real interactions with non-bag objects (`p1-golden-events.md`) | whole-clip hand-corrected tracks of the golden clips do not exist (golden B: 10-s windows with no labelled event, checked) | — (structural) |
| D6 Team 1 tracks | 9 val clips: steal found (1/1, both ownership models), 0/6 handoffs; transformer raises 30 abandoned + 15 unattended on fragmented bag tracks (unscored) | golden D6 run once at `08ab1cf` on Ahmad's delivered tracks (verified frozen: commit, config, both weight hashes, 8/8 clips, coverage): rules 1 TP / 70 FP / 10 FN (micro F1 0.024), transformer 0 / 170 / 11; failure analysis `golden_d6_analysis.py` (`p1-golden-events.md` §3). RGB-fused rerun (Kaggle `golden` scores, parity 22/22): identical events and P/R/F1, evidence values only (§3.4) | — |
| Throughput | Team 2 stage, laptop CPU: 15× real time with transformer + W32, 203× rules only | RGB per-person cost (adapter, §6a) | — |
| X3 W&B | 13 offline runs on Drive, copied to `outputs/wandb-offline/` | not synced | P1's `wandb login` |

## Current status (2026-12-12, history)

"Real" = run on MEVA data (dataset v2, split df71769) with results on Drive; "synthetic" = code and
CPU tests on generated data only. Test numbers wait for decision 0010 (approved by P1 only) and its
rule 1 (fusion weight frozen on val first), enforced by `final_eval.require_frozen`.

| ID | Real evidence | Synthetic only / not yet | Waiting on |
|---|---|---|---|
| A1 pose extraction | train + val, 27,436 windows (`poses/rtmpose-m-v2`, data-v2 gate passed) | test poses not extracted | 0010 accepted + fusion weight frozen |
| A2 same pose model as Team 1 | RTMPose-m via rtmlib, settings read from `configs/perception.yaml` | parity on Team 1's real `tracks.jsonl` not measured | Team 1 tracks |
| A3 keypoint model from scratch | 11 full runs; W32 base selected and frozen (val 0.7235 ± 0.0031) | — | — |
| A4 P2 split and classes | split v2, manifest v2 (sha 69ff8212…), 8 classes | — | — |
| A5 shared loader / script | P2's manifest and split read as is | separate training entry points (by design, documented) | — |
| A6 test macro-F1, per class | — | `final_eval.py` (synthetic tests) | 0010 + rule 1 |
| A7 keypoint vs RGB table | keypoint side on val | table not filled; Dec 6 gate missed | Mariam's v2 probabilities |
| A8 three seeds | W32 base seeds 0, 1, 2 (val) | test per seed | 0010 + rule 1 |
| B1 person size | val, bins fixed on train (< 50 px: 0.24 … ≥ 200 px: 0.78) | test per bin | 0010 + rule 1 |
| C1 late fusion | — | `fusion.py`, `run_fusion`, `check_p2_val` offline; in the pipeline `behavior.run --rgb-scores` fuses per person and time at the frozen weight, refused until it is frozen (synthetic tests) | Mariam's val/test probabilities; her per-person RGB scores in the pipeline |
| C2 four-model table | — | `run_fusion` reports each P2 model on matched windows (synthetic) | Mariam (MViTv2-S, Qwen3-VL) |
| C3 privacy gap | — | — | C2 |
| D1–D4 event engine | W32-s0 and P3's pair transformer (`transformer-s0/model.pt`, sha256 cc3e8fd1…, threshold 0.3, hold 0.5 s from `configs/ownership/pipeline.yaml`) run together in `behavior.run`, no fallback (checked with warnings as errors); outputs pass `contracts.validate` | seven-indicator scenario check (`evaluation.team2.event_scenarios`, 160 synthetic val scenes, commit 096f171): events with rules / transformer ownership vs with the scripted ownership, micro F1 0.839 / 0.842, macro 0.633 / 0.684; two engine fixes from it (below) | real tracks |
| D5 rules on ground truth | handoff on MEVA val GT tracks (P3's run with this engine; 96 transfers, 265 clips, ±2 s, one seed): rules P 0.587 R 0.281 F1 0.38; transformer at 0.3 / 0.5 s P 0.320 R 0.677 F1 0.435 (`switch_hold_sweep_val.json`, Drive). MEVA has no abandon / steal labels, so the other indicators have no real GT | — | golden events (Golden C, `evaluation/team2/GOLDEN_EVENTS.md`); rerun after the engine fixes needs the MEVA annotation pack |
| D6 event F1, GT and Team 1 tracks | — | golden: D5 (MEVA boxes) 0/11; D6 (Team 1 tracks) rules 1/11, 70 FP; transformer 0/11, 170 FP; RGB-fused identical | — |
| X1 no tuning on test/golden | no test file read by any run (`eval_test: false`, verified) | — | — |
| X2 design doc + review | doc written and updated with results | teammate comment not recorded | Tia |
| X3 W&B logging | every run logged offline with commit, config, dataset, seed (13 offline runs on Drive) | **not synced to W&B** | a working W&B key |
| X7 "why" note | `behavior/actions/README.md` | — | — |
| X8 privacy | person crops shown only in the interactive session, never saved | — | — |

"Old branch" = `hanan/event-engine` @ `679c3a5`: the earlier P1 implementation, preserved and not merged. The restart branch `hanan/p1-restart` starts from P2's `7ac7470`.

## A. Keypoint-only action recognition

| ID | Requirement (verbatim intent) | Source | Plan / files | Experiment | Metric | Acceptance | Status | Dependencies / blockers |
|---|---|---|---|---|---|---|---|---|
| A1 | Pose extraction on MEVA track clips | WP p3, p7 ("P1: pose extraction on MEVA track clips") | `behavior/actions/pose_extract.py` (exists on old branch, already reads P2's manifest format) → pose `.npz` on Drive | Pilot on a train subset, then all of train/val/test | Coverage: % of windows with ≥ N posed frames; joint confidence distribution | Every manifest record has a pose file or a logged reason; pilot inspected by Hanan | implemented on restart branch (synthetic tests; reads a P2-format manifest); not run on MEVA | P2's manifest on Drive; MEVA videos on Drive; Colab GPU |
| A2 | Same pose model as Team 1, so train and test match | WP p7 (open question "Pose source") | RTMPose-m body7 via rtmlib, settings read from `configs/perception.yaml` `privacy` (192×256, kpt thr 0.3) | — | Parity check: same keypoints as Team 1 on one frame | Same model URL and input size as Team 1 | implemented on old branch | Team 1 `tracks.jsonl` carries `kpts` (contract v0.1 does) |
| A3 | Spatio-temporal model trained **from scratch** on pose sequences, **sees no pixels** (e.g. ST-GCN) | WP p3; SC p2 (model 1) | `behavior/actions/{stgcn,dataset,train}.py`, `configs/actions/stgcn_pose.yaml` (old branch) | Baseline: one seed on full train, select on val | Macro-F1, per-class accuracy (val, then test) | No RGB/object-appearance input; config + commit + seed in W&B | implemented; driver `hz-stgcn-train.ipynb` (dev runs score val only; synthetic smoke run only); no real run | A1; one-page design doc reviewed (WP p5) |
| A4 | P2's shared split and class mapping | WP p3, p7 | Read `data/splits/*.csv`; class order = `clip_loader.LABEL_TO_IDX` (6 classes) | — | — | Same IDs and class order as P2 | configs switched to P2's 6 classes in P2's order (test enforces it) | Split is **provisional**; golden clips overlap the test split (see P1.0) |
| A5 | Shared clip loader and training script | WP p4 ("Shared clip loader and training script") | Reuse `behavior/actions/clip_loader.py` (P2) for frames and manifest; agree on a shared train entry point with P2 | — | — | One loader for both models | in progress | Coordination with P2 |
| A6 | Macro-F1 and per-class accuracy on the MEVA test split | WP p1 | `behavior/actions/metrics.py` (old branch) or `evaluation/team2/` | Final test once, after val selection | Macro-F1, per-class acc | Test scored only for the final selected model | implemented (`--eval-test` opt-in); not run | A3 |
| A7 | Keypoint vs RGB table, one seed, by Gate Sun Dec 6 | WP p7 | — | Full run | Macro-F1 | Table with both rows | **at risk** (today Dec 5) | A1, A3, P2's MViTv2-S |
| A8 | Extra seeds for reported results | WP p6, p7 | — | 3 seeds for final rows | mean ± sd | — | not started | A3 |

## B. Person-size analysis

| ID | Requirement | Source | Plan / files | Experiment | Metric | Acceptance | Status | Dependencies |
|---|---|---|---|---|---|---|---|---|
| B1 | Accuracy by person size in pixels | WP p3, p7; SC p2 | Size = actor box height, original pixels (manifest boxes); bins fixed on **train** distribution (P1.0 D) before any test score | Per-bin metrics on val, then test | Macro-F1, accuracy, n, class support per bin | Bins decided by Hanan before results are seen | in progress (P1.0 measures distributions) | P1.0 D; A3 |

## C. Late fusion and the privacy–utility comparison

| ID | Requirement | Source | Plan / files | Experiment | Metric | Acceptance | Status | Dependencies |
|---|---|---|---|---|---|---|---|---|
| C1 | Late fusion of models 1 and 2 | SC p2 (model 4); WP p3 | `behavior/actions/fusion.py` (old branch): align by sample_id and class order; weight chosen on val | Fusion on val, then test | Macro-F1 | Same IDs and class order; weight never chosen on test | implemented on restart branch (synthetic) | P2's val/test probabilities with sample_ids |
| C2 | One table of four models (keypoint, RGB, VLM, fusion) on the same split | WP p4; SC p2 | Joint results doc with P2 | — | Macro-F1, per-class acc | Same split and IDs for all four | not started | P2's MViTv2-S and Qwen3-VL runs |
| C3 | Privacy headline: keypoint vs RGB gap | WP p4; SC p1 (Done #4) | Report the gap with seeds | — | ΔMacro-F1 | Backed by measurement | not started | C2 |

## D. Event engine

| ID | Requirement | Source | Plan / files | Experiment | Metric | Acceptance | Status | Dependencies |
|---|---|---|---|---|---|---|---|---|
| D1 | The 7 indicators: unattended, abandoned, handoff, taken by non-owner, left in zone, restricted-zone entry, loitering | WP p2, p3; SC p1 | `behavior/events/{engine,common,zones,ownership_rules,transfer_rules,zone_rules}.py` (old branch, 32 tests) | — | — | All 7 fire on synthetic scenes; no thresholds in code | ported to restart branch unchanged (synthetic tests pass) | `configs/indicators.yaml` is joint: Team 1 reviewer on the PR |
| D2 | Thresholds and zones in config, so Airbus can add indicators without code | SC p1; WP p2 | `configs/indicators.yaml`, `configs/zones/<camera>.yaml` | — | — | New indicator = YAML + rule | ported to restart branch | Team 1 reviewer for `configs/indicators.yaml` (joint file, WP p4) |
| D3 | Input tracks + actions + ownership + config → `events.json` | WP p5 | `behavior/run.py`; contracts `Event` | — | — | Output validates with `contracts.validate events` | ported to restart branch | P3's ownership model output; P1/P2 action probabilities |
| D4 | Event times, people, objects, confidence and evidence | SC p1 | `Event.evidence` (values, rule, model_scores) | — | — | Every event carries evidence | ported to restart branch | — |
| D5 | Rules-on-ground-truth baseline number (Gate Nov 29) | WP p7 | Run on MEVA GT tracks | Baseline | Event P/R/F1 per indicator | Scored with P3's command | not done | Golden events (2 deliberate clips so far, Nour's branch); Tia's `evaluation/team2/score.py` (unmerged) |
| D6 | Event F1 on hand-corrected and on Team 1's tracks (end to end) | WP p2, p7; behavior/AGENTS.md | Two runs | Golden set only for final scoring | Event P/R/F1, ±2 s | Reported twice | done: D5 (`b4f53fe`) and D6 (`08ab1cf`), each run once; RGB-fused D6 (`6124df8`) identical P/R/F1 | — |

## Cross-cutting practices (WP pp. 5–6)

| ID | Requirement | Source | How it's met | Status |
|---|---|---|---|---|
| X1 | Eval before modeling; never train or tune on the golden set | WP p5 | P1.0 checks golden overlap; test and golden data never used for selection | in progress: **open issue**, the golden clips sit inside P2's test split |
| X2 | One-page design doc before big work; one teammate comments | WP p5 | `docs/results/p1-design-keypoint-action-model.md` (draft); review requested from P3 (and P2 for data/fusion) | drafted, awaiting teammate comment |
| X3 | Every run in W&B with commit, config, dataset version and seed | WP p5; AGENTS rule 7 | Notebook logs all four; tags `team-2` | in progress |
| X4 | Ablations answer a question; one seed first, extra seeds for report rows | WP p6 | — | — |
| X5 | Small PRs, `make check`, cross-workstream review | WP p6 | P3 reviews action PRs | — |
| X6 | Thursday: one number and two failure cases | WP p6 | Failure analysis in each stage's notebook | — |
| X7 | One-page "why" note in the folder | WP p6 | `behavior/actions/README.md` (old branch has a draft) | not started on restart branch |
| X8 | Privacy: no face features; heads blurred in anything shown | SC p1; AGENTS rule 1 | P1.0 images blurred and not exported until checked by a person | in progress |

## Changes to this matrix
- 2026-12-05: created from both PDFs; status reflects the old branch and the P1.0 restart.
- 2026-12-05: design doc drafted; pose pilot notebook `hz-pose-pilot.ipynb` + `configs/actions/pose_pilot.yaml` added (synthetic smoke run only).
- 2026-12-05: pose extraction, ST-GCN, metrics, fusion brought from the old branch unchanged; configs set to P2's classes; `rtmlib` added to the `behavior` extra.
- 2026-12-06: streaming extraction with public-S3 fetch, activity-centred windows, opt-in test scoring, `min_pose_points`; training notebook `hz-stgcn-train.ipynb` + `configs/actions/pose_extraction.yaml` (synthetic smoke run only).
- 2026-12-06: merged P2's frozen split v1 (8 classes, enter/exit added); P1 configs, class order and manifest/pose versions moved to v1.
- 2026-12-06: W&B offline in the P1 notebooks (logs on Drive under `wandb/`, to sync later); P1.0 notebook fetches annotations at `ann_commit` and asserts they rebuild split v1 exactly (`data_stats.annotation_match`).
- 2026-12-06: ST-GCN training resumable (`last.pt` each epoch, exact resume, `train_log.jsonl`, same W&B run); event engine (D1–D4) ported from `hanan/event-engine` unchanged.
- 2026-12-06: unattended driver `hz-p1-driver.ipynb` + `behavior/actions/run_notebooks.py` + `configs/actions/p1_driver.yaml` (exploration → pilot, stop at first failure, person-image outputs never saved).
- 2026-12-06: real-data driver run `20261206-121914` passed (exploration + pose pilot); findings and proposed window/coverage/height-bin decisions in `p1.0-meva-action-data.md` §5 (awaiting approval). Full extraction split into `hz-pose-extraction.ipynb` (driver sequence `extract`); count-only shortcut baseline added to the training notebook; driver saves progress every 5 min during long cells.
- 2026-12-06: approved: full CPU extraction, `min_pose_points` 0, height bins `[50, 100, 200]`, count-only baseline. Window scheme kept open (32 in config): alternatives compared on train/val (`data_stats.window_options`, p1.0 §6); fixed-length resampling rejected (keeps the duration cue as tempo, incompatible with continuous tracks). Empty skeleton sequences: dropped in training, uniform probabilities + scored as abstentions in evaluation and fusion.
- 2026-12-06: window study (`window_study.py`, `hz-window-study.ipynb`, driver sequence `compare`): identical training at 8/16/32 points, count-equalised probe with freeze control and retrained reference, val only. Abstentions reported per class in `evaluate`. Design doc decisions D-W1–D-W3 and D-E now cite [G20], [D22], [H19], [GE17], [Y18].
- 2026-12-07: clean window study (`runs/window-study-r2`, seed 0) approved as preliminary val results. Temporal-thinning study set up (`thinning.py`, `window_study.run_thinning_study`, `hz-thinning-study.ipynb`, driver sequence `thinning`): crop and stride thinning behind a fill-pattern artifact screen, `pad_full` deployment proxy, really-full val windows, per-height for every condition, seeds 0–2, paired differences, pre-registered worst-case selection. Design doc D-W4, D-W5 cite [L18], [LV19], [W16], [D22], [S20], [B21], [H19].
- 2026-12-07 (before any training): pre-flight checks added (`thinning_checks.py`, `hz-thinning-checks.ipynb`, driver sequence `thinning-checks`): pose and dataset fingerprints, exact re-scoring of the seed-0 baselines, class-wise count/span distortion report; the study trains only the approved plan on the same commit. Selection rule revised from worst case over probes to the one-SE rule on `original` macro-F1, `pad_full` only as tie-breaker ([BF84], [H09]). Atomic `best.pt`/`metrics.json`/study writes.
- 2026-12-07: first window-study launch invalid: an interrupted driver left its kernel running and a relaunch trained into the same `W8-s0`/`W16-s0` folders (duplicated epochs in `train_log.jsonl`). Kept in `runs/window-study` (marked `COMPROMISED.md`), not used. Fixes: the driver kills its kernel tree on any exit (`run_notebooks.py`), one writer per run folder (`runlock.py`), verified local pose copy (`pose_cache.py`). Clean rerun in `runs/window-study-r2`; method unchanged.
- 2026-12-08: pipeline audit (`p1-audit-2026-12-08.md`, `behavior/actions/annotation_audit.py`): the split's actor is an object in 6,618 / 32,903 rows (critical, C1), persons count as object candidates in the manifest (C2), event conditions split on one noisy sample (M1). Window study and thinning runs superseded; no training until the real-data gate (G1–G10) passes; split v2 proposed to P2.
- 2026-12-08 (recovery): split v2 built and checked on the real annotations (G1, G2 pass: only `actor_id` changes, 2 rows dropped); transfer actor order carries no role (M7); `pose_migrate.py` reuses a v1 pose only when every extraction input is identical; `data_gate.py` + `hz-data-v2.ipynb` run G1–G7 on real data (G3 passes on 54 clips, v1 fails it); new H3 (object presence predicts the class for the Pose + Object model) and L5 (P1.0 strips did not blur heads; fixed); event engine M1 and M8 fixed; staged retraining plan of 10–15 runs; decision 0010 proposed for test eligibility. Nothing retrained, test untouched.
- 2026-12-08 (one dataset): P2's corrected split (df71769) equals P1's independent rebuild in all 32,903 rows; merged as the one split v2 for P1 and P2, P1's copy removed (history 9af4f98); `build_manifest.py` skips the 2 no-person rows (d2f97af, for P2's review); golden overlap denominators reconciled (94.8 % of 6-class test windows, 77.7 % of all); closed-set recognition and detector-box shift documented as separate limitations; screening seeds 0–1 exploratory, seed 2 for contenders final; Colab steps in the audit §9. Nothing retrained, test untouched.
- 2026-12-11: thinning study on v2 complete (Kaggle `20261211-113443`, 11 runs): **W32 base selected and frozen** by D-W5 (val macro-F1 0.7235 ± 0.0031, 3 seeds; `configs/actions/p1_final.yaml`). A3 and A8 reach **full run, 3 seeds (val)**; B1 has val numbers per height bin (< 50 px: 0.24). Crop thinning dropped at screening (−0.013 original, no gain on full windows); full-window proxy drops the model to 0.40 (pick_up/put_down ≈ 0). Results: `p1-thinning-study-v2.md`. Test evaluation prepared, not run: `final_eval.py`, `hz-test-poses` / `hz-final-eval` (driver sequences `test-poses`, `final-eval`), refused until decision 0010 is accepted; fusion reads P2's `mvit_train.py` probs format. GPU resume fix `db6824c`.
- 2026-12-11 (later): decision 0010 approved by @HananZ29 (approvals table in the decision; others pending). Real val files of W32-s{0,1,2} verified (`study_report.verify_runs`: every number recomputed from `val_probs.npz`). Report figures drawn by `study_report.figures`; kept on Drive `results/p1-figures/` and locally (`docs/results/figures/README.md`), not in this repository's git (CI blocks `.png`). Event engine checked with the frozen checkpoint (loads, scores, evidence, contract-valid outputs). Fusion split into its own step (`run_fusion`, from saved test probabilities; `check_p2_val` on val any time) for both P2 models (`p2_runs`: MViTv2-S, Qwen3-VL); driver sequence `fusion` (`hz-fusion`). matplotlib added to the `behavior` extra for the figures.
- 2026-12-11 (night): "Current status" table added (real vs synthetic per requirement). Test-pose extraction and test scoring now also require decision 0010 rule 1: the fusion weight with MViTv2-S chosen on val and committed (`frozen_fusion_weights` in `p1_final.yaml`, block printed by `hz-fusion`). W&B: 13 offline runs on Drive, not synced.
- 2026-12-12: P3's ownership checkpoint verified (sha256 matches `team2-ownership.md`) and run with the frozen W32-s0 model in `behavior.run`. Seven-indicator synthetic scenario check added (`evaluation/team2/event_scenarios.py`, val seed only; scripted ownership as reference, so it measures ownership effects with the engine fixed, not real accuracy). It found two engine faults, fixed with regression tests: a passer-by next to the new owner after a handoff raised taken_by_non_owner; and tracks missing for 1–3 s (bags detected in bursts) ended unattended stretches and zone stays, so unattended almost never fired and abandoned fragmented (now `defaults.max_track_gap_s` = tracker `lost_track_seconds`, 3 s). Remaining, not changed: when the giver is not detected during an exchange, a handoff is reported as taken_by_non_owner (observability limit). Late fusion usable in the pipeline (`--rgb-scores`, frozen weight only). Golden event label format written for Golden C. Nothing retrained; test and golden untouched.
- 2026-12-13: P2 delivered MViTv2-S on split v2 (val only; no commit hash, one seed, no test probs). Checked against ours (5,120 / 5,120 windows, labels and class order identical), compared on val (`val_compare.py`, `p1-val-comparison.md`) and **fusion weight frozen at 0.5 per seed** (decision 0010 rule 1). Team 1's val tracks (run 133f92b, 9 clips) validated, matched to MEVA boxes, and run through the full Team 2 stage with W32-s0 and both ownership models; detector-box shift and MEVA-labelled events reported (`p1-real-data-validation.md`); throughput measured. Five figures added (`figures/README.md`). Nothing retrained; test and golden untouched; 0010 still Proposed.
- 2026-12-13 (later): P2's golden event labels audited (`golden_audit.py`); D5 run once on the golden clips at `b4f53fe` (`golden_eval.py`, MEVA boxes; result and why it is structurally limited in `p1-golden-events.md`); D6 waits for Team 1's golden tracks. Consolidated report `p1-final-results.md` (methods, every number with its source, requirement completion, limitations, reproduction); five figures added (`p1_final_figures.py`).
- 2026-12-13 (15:30): Drive and repository rescanned (inventory in `p1-final-results.md` §14). New: P2's split-v2 blur ablation (cost 0.026). Still absent: Team 1 golden tracks, P2 test probabilities and per-person RGB scores, a split-v2 VLM run, decision 0010 approvals. Golden B checked and unusable for D5.
- 2026-12-13 (evening): P2 delivered `test_probs.npz` / `test_metrics.json` (verified without reading a score: ids, labels, classes, checkpoint) and approved 0010 on `mariam/approve-0010`; 0010 still needs P3, Nour and Team 1. P1 added the per-person RGB adapter (`rgb_runtime.py`, parity 22/22 on val), the golden-tracks driver and Kaggle notebook for D6 (blocked on Team 1's weight files), `test_compare.py` for the test tables and figures, and proposed decision 0011 (accept 0010 with one approval per team).
- 2026-12-13 (night): P2's approval of 0010 (8ad336b) merged locally; 0010 and 0011 stay Proposed. P1 cannot accept 0011 alone (joint decision; P2 and Nour are its deciders). P1's independent evaluation mode added (`independent_eval.py`, protocol `p1-independent-evaluation.md`): same frozen protocol, results in `results/p1-independent`, marked; the team gate is unchanged. P2's data-size ablation verified and recomputed (`p2_data_size.py`: 35 % 0.800 vs 100 % 0.837 at 4 epochs). P2's balanced Qwen3-VL sample verified; four models compared on its 400 val windows (`subset_compare.py`); the test sample runs inside `final-eval-independent`. Golden tracks delivered by Team 1 are verified instead of regenerated (`verify_delivered`). Nothing retrained; test and golden untouched.
- 2026-12-13 (late night): Ahmad delivered Team 1's golden tracks (zip + `run.json`). Verified as the frozen val run (commit `133f92b`, config and both weight sha256, 10 fps, 8/8 clips, coverage ≥ 1.000, contract), copied to P1's Drive `tracks/team1-golden/` (originals untouched). D6 run once at `08ab1cf`: rules 1/11 (70 FP), transformer 0/11 (170 FP). RGB scores for the golden tracks need the GPU `golden` sequence; they are evidence only.
- 2026-12-14: Kaggle `golden` finished (`6f84b00`, GPU): delivery re-verified, adapter parity 22/22 on val, RGB scores for all 28,553 person windows on the 8 golden clips. RGB-fused D6 run once at `6124df8` into `outputs/p1-golden-events-d6-rgb/`: the same 71 / 170 events and P/R/F1 as keypoint-only D6; only `evidence.model_scores` change (events never read action scores). `final-eval-independent` stopped twice before scoring (second: gate, manifest not pulled); fixed in `2427911`, dry-run end to end locally with random test probabilities; not yet relaunched. Test still unscored. Presentation brief `p1-presentation-brief.md`.
- 2026-12-14 (later): third `final-eval-independent` launch at `c4ac74a` finished (driver `20261214-075344`, run `20261214-075550`, 2× T4, 360 s): status ok, protocol sha256 matches, `official: false`, val re-check exact, 5,463 / 5,463 test windows with 0 dropped. Test macro-F1: keypoint 0.704 ± 0.009, RGB 0.853, fusion 0.870 ± 0.004; paired RGB − keypoint +0.149, fusion − RGB +0.017 (all CIs exclude 0). Negatives kept: fusion < RGB under 50 px; keypoint transfer 0.567. Consolidated by `p1_test_report.py`; nothing tuned or rerun. Public `behavior.run` CLI reproduces the delivered D6-RGB ownership and events byte for byte on G508 and G299 (both ownership models).
