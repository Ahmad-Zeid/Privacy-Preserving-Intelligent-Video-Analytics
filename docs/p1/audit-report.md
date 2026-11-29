# P1 audit report: implementation and methodology (before corrections)

Branch `hanan/event-engine` at commit `f5de99d` (4 commits on top of `main` `200a860`). Audited
against `docs/project-scope.md`, the Team 2 work plan and the Team 1 pipeline code. Written **before**
any correction, as a record of what was wrong. Fixes and their test evidence are in
[evidence-report.md](evidence-report.md).

**Method:** every source file in `behavior/actions/`, `behavior/events/` and `behavior/run.py` was
read in full. Team 1's `perception/run.py`, `perception/tracks_writer.py`,
`perception/privacy/head_blur.py` and `serving/pipeline/render.py` were read for parity and
integration. Suspected defects were **reproduced with a probe script** (scenes below) before being
marked FAIL. Passing tests were not treated as evidence of correctness.

Status legend: **PASS** (verified by reading the code and by a test or probe), **FAIL** (defect
reproduced or certain from the code), **PARTIAL**, **BLOCKED** (needs P2, P3 or Team 1),
**NOT VERIFIED**.

## 1. Compliance matrix

| # | Requirement | Status | Evidence |
|---|---|---|---|
| A1 | Keypoint-only model (no object geometry) trainable from scratch | **PARTIAL** | `object_nodes: false` zeroes the object nodes at train *and* test time (`windows.py:68`, `dataset.py`), so there is no masking-only leak. But the pose-only model still has a 19-node graph: 2 always-empty nodes connected to the wrists change the wrists' adjacency normalisation (`graph.py`, `stgcn.py:24`). That is not strictly the 17-joint model, and there is only **one** config file, so the two experiments are not separately defined. |
| A2 | Pose + Object as a separate, clearly labelled extension | **PARTIAL** | Exists, but it is the *default* (`configs/actions/stgcn.yaml`, `object_nodes: true`), so it effectively replaced the required model. |
| A3 | Genuine spatial and temporal graph convolution | **PASS (with caveat)** | `GraphConv` aggregates over a normalised adjacency × learnable edge importance (`stgcn.py:24`), and the temporal conv is (9×1) (`stgcn.py`). Caveat: it uses ST-GCN's *uniform* partitioning (one adjacency), not the paper's 3-subset spatial partitioning. This is valid (the paper reports it as an ablation) but must be stated. |
| A4 | Topology, tensor shapes, confidence handling | **PASS** | 19 COCO edges match the COCO-17 skeleton; (N, 3, T, V); joints below 0.3 are zeroed (`windows.py`); flip swaps L/R pairs. Tested. |
| A5 | **Training and deployment produce equivalent inputs** | **FAIL** | (i) Training resamples the *whole activity span* (2–30+ s) to 32 frames (`windows.py:62`), while deployment uses fixed 3.2 s windows (`predict.py:78-82`), so the time scale differs by up to 10×. (ii) Deployment **drops frames without keypoints** (`predict.py:83`), compressing time, while training keeps them as NaN rows. (iii) Frames are indexed, not timestamped, so dropped frames are not handled. |
| A6 | Object selection free of label leakage | **FAIL** | The pose manifest takes `object_boxes` = *the object of the target activity* (`pose_extract.py:13`), which comes from the label annotation. Object presence alone then predicts "object action vs person-only action". At deployment the object is the nearest track within 1.5 m (`predict.py:50`), a different and label-free rule. This is privileged information. |
| A7 | Split leakage (same video or overlapping windows across splits) | **FAIL → validation only** | Nothing checks it. The split is P2's; P1 should *validate* it, not create one. |
| A8 | Pose model and joint order match Team 1 | **PASS** | Both read `configs/perception.yaml` `privacy.pose_model`/`pose_input_size`, call rtmlib `RTMPose(...)` with the default COCO-17 order (`head_blur.py:32`, `pose_extract.py`). Boxes are in original-resolution pixels on both sides (`perception/run.py` clips to `[w, h]`). Scores are raw SimCC maxima (not bounded to [0, 1]) on both sides. |
| A9 | 10 fps sampling | **PARTIAL** | Team 1 samples `step = round(src_fps/10)` with `t = frame_idx/src_fps` (`perception/run.py`). The training manifest has frame indices but no fps check, so a 30 fps manifest would silently train at 3× time scale. |
| A10 | Missing keypoints in deployment | **PARTIAL** | Team 1 writes `kpts=None` unless all 17 joints are present (`tracks_writer.py:25`), and our code handles None. Frames with *partly* missing joints never reach us from Team 1 but do occur in training (RTMPose always returns 17 joints, so not in practice). Consistent. |
| B1 | Label encoding, CE loss, train/eval modes, val-based checkpoint | **PASS** | `train.py`: `model.train()` in the loop, `model.eval()` + `no_grad` in `predict_probs`, best epoch by val macro-F1, test used only after selection. |
| B2 | **Macro-F1 correct** | **FAIL** | Averages only over classes present in `y_true` (`metrics.py:22`), so false positives into an absent class are ignored. Probe: y=[0,0,0,0], p=[0,0,1,1] gives **0.667**; the standard definition (scikit-learn: classes in y_true ∪ y_pred) gives **0.333**. |
| B3 | Per-class accuracy, support, confusion matrix | **PARTIAL** | Per-class recall is correct; support is reported only per height bin; the confusion matrix is computed but **not saved** (`train.py` `evaluate`). |
| B4 | Reproducible seeds | **FAIL** | The dataset holds one `np.random.Generator` (`dataset.py:40`). With `num_workers=2`, every worker gets a copy of the same state, so augmentations repeat across workers and depend on the worker count. |
| B5 | Class imbalance | **PASS** | Inverse-frequency CE weights from the train split only (`dataset.py`, `train.py`). |
| B6 | Single-label vs multi-label | **BLOCKED (P2)** | MEVA activities overlap in time (e.g. carrying while on the phone). The formulation is softmax single-label; this is a class-contract decision for P2. |
| B7 | Reproducibility record | **PARTIAL** | Logs commit, seed, config and pose_dir. Missing: dataset fingerprint/split manifest, pose model id, dirty-tree flag, library versions, and a saved resolved config file. |
| C1 | Person size from original-resolution boxes | **PASS** | Median of the window's GT/tracker box heights in video pixels (`windows.py:31`). |
| C2 | Size-bin definition, counts, macro-F1 per bin, class mix per bin | **PARTIAL** | Bins `[100, 200]` are fixed a priori in config, with counts. No macro-F1 per bin and no class distribution per bin, so a bin difference could just be a class-mix difference. Not separated from pose reliability. |
| D1 | Fusion: class order, matched ids, weight chosen on val only | **PASS** | `fusion.py` checks class lists, joins on `sample_id`, picks the weight on val and reports on test. |
| D2 | Fusion: temporal alignment, probability check, missing predictions | **PARTIAL** | No check that both models scored the **same time window** of a sample, no check that inputs are probabilities, and silently dropped samples are not reported. |
| D3 | Fusion executed | **BLOCKED (P2)** | Needs P2's RGB predictions. |
| E1 | 7 indicators implemented and configurable | **PASS** | Registry `engine.py`; every threshold and zone in YAML. |
| E2 | **Unattended requires a still, uncarried object** | **FAIL** | Rule uses only ownership states (`ownership_rules.py:24`); the placeholder sets "unattended" whenever the owner is far (`nearest_person.py:107`), with no stillness check. Probe (a): owner leaves, a stranger carries the bag off at t=15; `unattended_object` runs **6.0–24.9 s**, through the theft. |
| E3 | Abandoned gap handling | **PARTIAL** | Engine delegates to the skeleton `abandoned.py`, which keeps a run open across **any** absence of the object (`abandoned.py:35`): two separate incidents 60 s apart merge into one event. |
| E4 | **Handoff needs evidence of transfer** | **FAIL** | Fires on ≥ 0.5 s of simultaneous contact alone (`transfer_rules.py:40-61`). Probe (b): a helper holds the bag with the owner for 2 s and leaves; the owner keeps it, and a **handoff is reported**. |
| E5 | **Taken-by-non-owner keeps the previous owner** | **FAIL** | Uses the *current* owner per frame (`transfer_rules.py:37`). Probe (c): when an ownership model switches the owner to the person carrying the bag off (P3's learned models will do exactly this), **no event** is produced. |
| E6 | Zone entry semantics | **PARTIAL** | A person already inside at their first observation is reported as an "entry" at t=0 (probe (g)); this is not flagged as unobserved. |
| E7 | Video ends during an event | **PARTIAL** | Events end at the last observation, but are not marked as still ongoing. |
| E8 | Edge-case tests (occlusion, irregular timestamps, multiple objects/occurrences, ownership changes, unknown owner, missing actions) | **PARTIAL** | 18 engine tests; most edge cases listed in the brief are not covered. |
| F1 | Event output schema | **PASS** | `contracts/schemas.py::Event`: times, persons, objects, zone, confidence, evidence. The file is `events.jsonl` in the repo (the work plan says `events.json`); the repo contract governs. |
| F2 | Team 1 dashboard renders all event types correctly | **FAIL (Team 1 file)** | `serving/pipeline/render.py:77` prints `"EVENT X: bag {objects} (owner {persons})"` for every type, which is wrong for zone entry and loitering. Report to Team 1; not changed by P1. |
| F3 | P3 scoring command | **BLOCKED (P3)** | `evaluation/team2/` is empty. |
| F4 | Zones match video resolution | **NOT VERIFIED** | Zone files declare `image_size`; nothing checks it against track coordinates. |
| G1 | Golden set not used for tuning | **PASS (process)** | Thresholds are PETS-derived defaults (`indicators.yaml`); no tuning code exists. The development/golden separation must be agreed with P2/P3. |
| H1 | Colab notebook paths and calls | **PARTIAL** | Calls match the function signatures; it must be updated for two experiment configs. The `windows.jsonl` input is BLOCKED (P2). |
| L1 | Literature review accuracy | **PARTIAL** | See §4. |

## 2. Confirmed defects, ranked by severity

| Rank | Defect | Where | Severity | Why it matters |
|---|---|---|---|---|
| 1 | Object chosen from the label's activity annotation in training, by proximity in deployment | `pose_extract.py:13`, `predict.py:50` | **Critical (validity)** | Label leakage would inflate Pose+Object results and fail at deployment. |
| 2 | Train/deploy window mismatch (duration, dropped frames, no timestamps) | `windows.py:62`, `predict.py:78-84` | **Critical (validity)** | The deployed model would see inputs from a different distribution than it was trained on. |
| 3 | Required pose-only experiment not separately defined; the extension is the default | `configs/actions/stgcn.yaml`, `graph.py` | **High (scope)** | The work plan's headline model was not the default deliverable. |
| 4 | Macro-F1 inflated by ignoring predicted-only classes | `metrics.py:22` | **High (reported numbers)** | It is the headline metric. |
| 5 | Unattended fires while the object is carried away | `ownership_rules.py:17-31` | **High** | False alarm, and wrong duration. |
| 6 | Handoff without transfer evidence | `transfer_rules.py:40-82` | **High** | Over-claims an ownership transfer. |
| 7 | Taken-by-non-owner lost when ownership switches | `transfer_rules.py:85-130` | **High** | Misses exactly the case it exists for, once P3's models are in. |
| 8 | Abandoned merges separate incidents across long gaps | `abandoned.py:35` (used by the engine) | Medium | Wrong event count. |
| 9 | Augmentation RNG shared across DataLoader workers | `dataset.py:40` | Medium | Results not reproducible across machines. |
| 10 | Fusion lacks window-alignment, probability and dropped-sample checks | `fusion.py:35-43` | Medium | Silent misalignment with P2's clips. |
| 11 | Incomplete reproducibility record; confusion matrix not saved | `train.py` | Medium | Report rule: every number traceable. |
| 12 | Size ablation lacks per-bin macro-F1 and class mix | `train.py` `evaluate` | Medium | Confounds size with class mix. |
| 13 | Split leakage not validated | (absent) | Medium | P2's split may put one video's windows in two splits. |
| 14 | Entry at first observation not flagged; ongoing-at-end not flagged | `zone_rules.py`, `engine.py` | Low | Honest event semantics. |
| 15 | Zone/video resolution mismatch not detected | `zones.py` | Low | Silent misplacement of zones. |

## 3. Unresolved dependencies (not fixable by P1 alone)

| Item | Owner | What is needed |
|---|---|---|
| MEVA window manifest, split, class list, single vs multi-label | P2 | Manifest per the format in `pose_extract.py`, with **object candidates per frame from a label-free source** (see fix 1), at 10 fps. |
| Same evaluation windows for the RGB model | P2 | Fusion needs both models scored on the same `sample_id` **and** the same `[t_start, t_end]`. |
| Ownership semantics: does the learned model switch owner on pickup? | P3 | The engine now keeps the pre-contact owner (fix 7). P3 should confirm. |
| Golden event set, development set, scoring command | P3 | `evaluation/team2/`. Thresholds may be tuned on the development set only. |
| Dashboard text for non-bag events | Team 1 | `serving/pipeline/render.py:77`. |
| `video_id → camera_id → zones` mapping | Team 1 | Needed for `--zones` in the API. |
| Keypoints in `tracks.jsonl` always from `configs/perception.yaml` RTMPose | Team 1 | Verified in code today; must stay that way. |

## 4. Literature review findings

- **Legend misuse:** RTMPose and Qwen3-VL are technical reports, and the skeleton+object papers are
  preprints, but they sat under conference/peer-reviewed headings. → Relabel as **[P]**.
- **Universal negative:** "No journal paper does ownership as learned sequence modelling" cannot be
  verified. → Rephrase as "we found none in our search".
- **Unconfirmed details** (keep, but flag): the first author of the TNNLS 2026 review (sources give
  "Liu" and "Li"); DeGCN volume and pages (the author copy and the citing paper differ); the venue of
  the Zhang VLM survey; the authors of the two Sensors 2025 surveys.
- **Missing design caveat:** our ST-GCN uses uniform partitioning, a simplification of Yan et al.'s
  spatial partitioning. This is now stated in the review and README.
- **Claims checked against search results:** MEVA (WACV 2021, CC BY 4.0, 37 activities), ST-GCN
  (AAAI 2018), CTR-GCN (ICCV 2021), PoseC3D (CVPR 2022; robustness to pose noise), MViTv2 (CVPR
  2022, 86.1% K400), Sun et al. TPAMI 45(3):3200-3225, Wu et al. TPAMI (DOI
  10.1109/TPAMI.2020.3026709), Kim et al. ESWA 303 (DOI 10.1016/j.eswa.2025.130658), Liu et al. P2VAD
  TNNLS 2025, Moon et al. (AAAI 2023; ~80% re-ID, ~87% gender from skeletons), SPAct (CVPR 2022),
  PETS 2006 (3 m / 30 s).

## 5. Probe evidence (reproduced before any fix)

The script built synthetic scenes with the same helpers as `tests/test_event_engine.py`:

```
(a) unattended_object [1] 6.0 24.9        # still "unattended" while a stranger carries it away from t=15
(a) taken_by_non_owner [3, 1] 14.0 24.9
(b) handoff without transfer: [('handoff', [1, 3])]
(c) taken when owner switches to taker: []
(e) macro_f1 ours: 0.6666666666666666  sklearn-style union would be: 0.3333333333333333
(g) [('restricted_zone_entry', 0.0)]      # person was already inside at their first observation
```
