# Face-Blind Video Analytics (Airbus × AUB CMPS 364)

A proof-of-concept video analytics system for **unattended objects and person–object behaviour**,
built **without facial recognition**. From a recorded clip, it:

- detects people and bags;
- blurs every head before any other model sees the frame;
- tracks each person and bag with an ID that stays inside that video;
- recognises what each person is doing (8 actions), from the skeleton and from head-blurred pixels;
- links each bag to its owner;
- flags events: unattended or abandoned object, handoff, object taken by a non-owner, object left
  in a zone, restricted-zone entry, and loitering.

Built by two teams for the AUB course CMPS 364 (Advanced Machine Learning, Fall 2026), as an
industry project with Airbus.

## Contents

1. [Project overview](#project-overview)
2. [System architecture](#system-architecture)
3. [Team 1: perception and integration](#team-1-perception-and-integration)
4. [Team 2: behaviour analytics](#team-2-behaviour-analytics)
5. [Final results](#final-results)
6. [Repository structure](#repository-structure)
7. [Installation](#installation)
8. [Trained models and data](#trained-models-and-data)
9. [Run the system](#run-the-system)
10. [Reproduce the results](#reproduce-the-results)
11. [Limitations and ethics](#limitations-and-ethics)
12. [Documentation](#documentation)
13. [Contributions, AI use and credits](#contributions-ai-use-and-credits)

## Project overview

**Motivation.** Airports and factories need to notice when a bag is left behind, handed to someone
else or taken by the wrong person. Airbus asked for a system that does this **without identifying
anyone**: no face recognition, no face embeddings, no demographic or appearance attributes.

**Research questions.**

1. Can perception (detection, tracking, re-identification) stay accurate when every head is blurred?
2. How much action-recognition accuracy does a pixel-free skeleton model give up against a
   head-blurred RGB model, and does combining them help?
3. Can ownership be inferred from motion and contact alone, and learned rather than hand-written?
4. Do these pieces produce correct, explainable events on real surveillance video?

**Two teams, one interface.**

| | Team 1: Video AI & System Integration | Team 2: Behavioral AI & Pattern Recognition |
|---|---|---|
| Members | Ward Hashish, Nour Sakr, Rozan Wehbe, Ahmad Zeid | Hanan Zoueihed, Mariam Sonji, Tia Charaf |
| Builds | detection, head blur, tracking, re-ID, end-to-end runner, API, dashboard | action recognition, late fusion, object-to-owner linking, event engine, event scoring |
| Code | [`perception/`](perception), [`serving/`](serving), [`evaluation/team1/`](evaluation/team1) | [`behavior/`](behavior), [`evaluation/team2/`](evaluation/team2) |
| Report | [`reports/final-team1/`](reports/final-team1) | [`reports/final-team2/`](reports/final-team2) |

The teams connect only through three JSON Lines files (`tracks.jsonl`, `ownership.jsonl`,
`events.jsonl`), defined and validated in [`contracts/`](contracts).

**Privacy rules** (enforced by CI, code review and the contracts): no face detection features, face
embeddings, emotion, demographic or appearance attributes. Head location is used only to blur it.
Track IDs are never linked across videos. No video, frames, labels or model weights are stored in git.

## System architecture

```mermaid
flowchart LR
    V[Raw video] --> S[Sample at 10 fps]
    subgraph T1["Team 1 · perception (perception/, serving/)"]
        S --> D["RF-DETR-M detection<br/>people + bags"]
        D --> P["RTMPose-m<br/>17 body keypoints"]
        P --> H["Head masking<br/>(blur before any other model)"]
        H --> K["ByteTrack + DINOv2 re-ID<br/>per-video track IDs"]
    end
    K --> TR[["tracks.jsonl<br/>boxes, keypoints, track IDs"]]
    H --> BV[["head-blurred video"]]
    subgraph T2["Team 2 · behaviour (behavior/)"]
        TR --> G["ST-GCN (P1)<br/>skeleton only, 3.1 s"]
        BV --> M["MViTv2-S (P2)<br/>head-blurred RGB, 16 frames"]
        G --> F["Late fusion (P1)<br/>w = 0.5, frozen on val"]
        M --> F
        TR --> O["Ownership (P3)<br/>rules · LR · GBM · MLP · GRU · LSTM · pair transformer"]
        O -->|"owner and state drive events"| E["Event engine (P1)<br/>7 indicators, configs/indicators.yaml"]
        F -.->|"evidence only, never a trigger"| E
    end
    O --> OJ[["ownership.jsonl"]]
    E --> EJ[["events.jsonl"]]
    EJ --> VIS["Annotated video, API and dashboard (serving/)"]
    OJ --> VIS
```

**Events are triggered by ownership, distance and time thresholds only.** Action probabilities are
attached to each event as evidence (what the people involved were doing), so an action-model error
cannot raise or suppress an event. RGB fusion is available in `behavior.run` (`--rgb-scores`) but is
**not** wired into the served end-to-end pipeline (`serving.pipeline.run`), which uses the keypoint
model alone.

## Team 1: perception and integration

Team 1 turns raw video into face-blind tracks and runs the whole system. Its report,
[`reports/final-team1/`](reports/final-team1), gives the methods, ablations and limitations; each
result has a page in [`docs/results/`](docs/results).

| Member | Work |
|---|---|
| Ward Hashish | SAM 3 pseudo-labels; RF-DETR-M fine-tuning by distillation and golden A evaluation; AWS deployment, upload API and dashboard; serving speed |
| Nour Sakr | Golden test sets A and B (sampling, labeling rules, CVAT labels); active-learning experiment |
| Rozan Wehbe | OSNet re-ID on MEVID with and without head blur; missed-head evaluation; small-person blur rule |
| Ahmad Zeid | Frozen and fine-tuned DINOv2 re-ID; tracker (per-class ByteTrack, stitching, filters); golden B and outage tests; end-to-end runner, `tracks.jsonl` contract, repository and CI |

### Main results (Team 1)

All results are on hand-labeled test sets that no model trained on (decision
[0008](docs/decisions/0008-golden-test-set-sampling.md)).

| Component | Baseline | Ours | Details |
|---|---|---|---|
| Detection, golden A mAP | COCO RF-DETR-M: 0.437 | **0.521** after distillation from SAM 3, with no human labels (+0.085, 95% CI +0.034 to +0.131) | [p1-final-detector-results.md](docs/results/p1-final-detector-results.md) |
| Re-ID with heads blurred, MEVID mAP / rank-1 | frozen DINOv2: 2.7 / 5.1; OSNet: 16.7 / 39.6 | **fine-tuned DINOv2: 20.6 / 47.5** | [p4-reid-comparison.md](docs/results/p4-reid-comparison.md) |
| Heads left visible, golden A | 28.9% | **7.5%** | [p3-reid-head-blur.md](docs/results/p3-reid-head-blur.md) |
| Tracking, golden B IDF1, people / bags | ByteTrack: 86.5 / 4.0 | **91.6 / 74.3** | [p4-tracker.md](docs/results/p4-tracker.md) |
| Bag tracking through two simulated 10 s outages, IDF1 | previous tracker: 26.4 | **64.2** | [p4-tracker.md](docs/results/p4-tracker.md) |

Serving speed (Team 1, [p1-serving-speed.md](docs/results/p1-serving-speed.md)): on an AWS
`g4dn.xlarge` (T4), the full pipeline processes 4.77 frames/s, about 3.2 minutes per minute of
video. **The end-to-end system is slower than real time**; only the Team 2 stage alone is faster
than real time (below).

## Team 2: behaviour analytics

Team 2 reads `tracks.jsonl` (and, for RGB actions, the head-blurred video) and produces ownership,
action evidence and events. A standalone copy of the behaviour stage, with a tested Windows
quickstart, is [HananZ29/faceblind-va-team2](https://github.com/HananZ29/faceblind-va-team2).

### P1: Hanan Zoueihed (keypoint actions, fusion, event engine, integration)

- **Pose extraction and preprocessing.** RTMPose-m (rtmlib, the pose model Team 1 runs) on MEVA's
  annotated actor boxes; 17 COCO joints at 10 fps; coordinates centred on the mid-hip and divided by
  the median box height; joints with confidence < 0.3 set to 0; no interpolation
  (`behavior/actions/pose_extract.py`, `windows.py`).
- **ST-GCN.** Input (3, 32, 17): x, y, confidence over 32 steps (3.1 s). Six graph-convolution blocks
  (64-64-128-128-256-256 channels, temporal kernel 9), normalised skeleton adjacency with a learnable
  edge-importance mask, residual connections; 1,727,220 parameters, trained from scratch
  (`behavior/actions/stgcn.py`, `train.py`). AdamW, lr 1e-3, cosine, weight decay 5e-4, batch 64,
  60 epochs, class-weighted cross-entropy; 3 seeds on a Kaggle T4.
- **Temporal-window study.** Windows of 8, 16 and 32 steps, each with and without **temporal crop
  thinning**, a training augmentation that keeps a random run of 8 to W consecutive posed steps
  (p = 0.5). The final report's Table 3 calls this variant "person crop"; that label is wrong: no
  spatial crop of the person is involved. Selection on validation only
  ([p1-thinning-study-v2.md](docs/results/p1-thinning-study-v2.md)).
- **Temporal annotation-shortcut analysis.** MEVA boxes a person only during the labelled activity,
  so the number and position of posed steps in a window encode the class. Probes that fill or freeze
  the window measure how much the model relies on this.
- **Person-size analysis.** Macro-F1 by person-height bin (bins fixed on train), for all three
  action models.
- **Late fusion.** p = w·p_keypoint + (1 − w)·p_RGB per person and time (nearest within 0.5 s);
  w = 0.5 chosen by 5-fold CV on validation clips and frozen before test (`behavior/actions/fusion.py`,
  `configs/actions/p1_final.yaml`).
- **Statistical evaluation.** Clip-level bootstrap CIs (2,000 draws), paired bootstrap for every
  model difference, 3 seeds; a held-out test scored once with a pre-registered protocol
  ([p1-independent-evaluation.md](docs/results/p1-independent-evaluation.md)).
- **Seven-indicator event engine** (`behavior/events/`, `configs/indicators.yaml`): unattended,
  abandoned, handoff, taken by non-owner, left in zone, restricted-zone entry, loitering; each a small
  state machine with YAML thresholds.
- **Pipeline integration.** `behavior/run.py` (tracks → ownership → events, with action evidence) and
  its use in Team 1's `serving.pipeline.run`.
- **Event evaluations.** Synthetic scenario check for all seven indicators; D5 (held-out golden clips
  on MEVA's boxes) and D6 (the same clips on Team 1's tracks), each run once
  ([p1-golden-events.md](docs/results/p1-golden-events.md)).

### P2: Mariam Sonji (MEVA data, RGB actions, VLM baseline, golden events)

- **MEVA dataset preparation.** Train/val/test split by recording date and hour (split v2), window
  manifest, video download and clip extraction (`data/scripts/`). Split v2 corrects the actor of each
  activity to the person, not the first-listed actor (`make_split.py`; checked independently by
  P1's `behavior/actions/split_v2.py`).
- **MViTv2-S with Kinetics-400 pretraining** (torchvision), new 8-class head, fine-tuned on 16 frames
  per 3.1 s window; AdamW (lr 1e-4), batch 8, mixed precision, class-weighted cross-entropy; Kaggle T4
  (`behavior/actions/mvit_train.py`).
- **Head-blurred RGB recognition** using Team 1's own blur function on every training and test clip.
- **Ablations:** blur vs no blur, and 35% vs 100% of the training data.
- **Qwen3-VL-4B zero-shot baseline** on a balanced 400-window subset (`behavior/actions/qwen_actions.py`).
- **Golden event annotation** of the 8 held-out clips ([labeling guide](docs/labeling/team2_golden_events_guide.md),
  `evaluation/team2/golden_events.py`).
- **Runtime RGB scores** per person track for fusion (`behavior/actions/rgb_scores.py`, `rgb_runtime.py`).

Details: [p2-mvit-actions.md](docs/results/p2-mvit-actions.md).

### P3: Tia Charaf (ownership and scoring)

- **Person–object pair features**: contact, co-motion, distance and their histories
  (`behavior/ownership/features.py`, `pair_inputs.py`).
- **Synthetic ownership dataset** with exact owner and state truth, including handoffs, thefts,
  returns and new IDs on return (`behavior/ownership/synthetic.py`).
- **Ownership models**: nearest person, rules baseline (`rules.py`), logistic regression and gradient
  boosting on 44 history features (`classic.py`), MLP, GRU, LSTM, and a **pair transformer** (GRU
  memory per pair, attention across all nearby people, a "no owner" token; `learned.py`, `train.py`).
- **Ownership metrics**: owner and state accuracy, time to correct owner, MEVA owner agreement
  (`evaluation/team2/ownership_eval.py`, `ownership_metrics.py`).
- **Switch-hold mechanism**: a new top person must stay on top for 0.5 s before replacing the owner
  (`configs/ownership/pipeline.yaml`).
- **Event scoring**: precision, recall and F1 per indicator with ±2 s matching
  (`evaluation/team2/score.py`, `evaluation/common/event_matching.py`).

Details: [team2-ownership.md](docs/results/team2-ownership.md).

## Final results

Team 1's perception results are [above](#main-results-team-1). Team 2's results below are all
computed by committed code from saved predictions; sources are linked per table.

**Data.** MEVA, 8 action classes (pick_up, put_down, carry, transfer, enter, exit, sit_down,
stand_up), split v2 by recording date and hour: 22,319 / 5,120 / 5,463 train / val / test windows
(265 val clips, 200 test clips; manifest SHA-256 `69ff8212…`).

### Action recognition, full validation and held-out test

Macro-F1 on the same windows for every model. Keypoint and fusion: mean ± SD over 3 seeds. Test CI:
clip bootstrap, seed 0. Source: [p1-final-results.md §4b](docs/results/p1-final-results.md).

| Model | Val macro-F1 (5,120) | Test macro-F1 (5,463, scored once) | Test 95% CI | Test accuracy |
|---|---|---|---|---|
| Keypoint ST-GCN W32, no pixels (P1) | 0.724 ± 0.003 | **0.704 ± 0.009** | 0.674–0.735 | 0.717 |
| MViTv2-S, heads blurred (P2, 1 run) | 0.840 | **0.853** | 0.839–0.864 | 0.873 |
| Late fusion, w = 0.5 (P1) | 0.857 ± 0.001 | **0.870 ± 0.004** | 0.859–0.886 | 0.884 |

Paired test differences (mean over seeds; seed-0 CI): RGB − keypoint **+0.149** (0.121–0.177);
fusion − RGB **+0.017** (0.013–0.028). Every paired interval excludes 0 on every seed. The fusion
gain is largest on `transfer`, the class behind handoffs (F1 0.698 → 0.762).

### Matched 400-window comparison with Qwen3-VL

P2's balanced test subset, 50 windows per class. **These numbers are not comparable with the
full-split table above.** Source: [p1-final-results.md §4b](docs/results/p1-final-results.md).

| Model | Macro-F1 | 95% CI (seed 0) |
|---|---|---|
| Keypoint ST-GCN | 0.744 ± 0.024 | 0.705–0.792 |
| MViTv2-S, heads blurred | 0.849 | 0.811–0.883 |
| Late fusion | **0.888 ± 0.004** | 0.860–0.923 |
| Qwen3-VL-4B, zero-shot | 0.260 | 0.204–0.315 |

Qwen − keypoint: −0.493 (−0.558 to −0.429).

### Ablations (validation only)

| Study | Setting | Val macro-F1 | Source |
|---|---|---|---|
| Window length (keypoint) | W8 / W16 / **W32** | 0.608 / 0.694 / **0.724** | [p1-thinning-study-v2.md](docs/results/p1-thinning-study-v2.md) |
| Temporal crop thinning (keypoint) | W16: 0.694 → 0.681; W32: 0.724 → 0.712 | not adopted | same |
| Head blur (RGB, 4 epochs) | no blur 0.863 → blurred 0.837 | cost 0.026 | [p2-mvit-actions.md](docs/results/p2-mvit-actions.md) |
| Training data (RGB, blurred, 4 epochs) | 35% (7,811 clips) 0.800 vs 100% 0.837 | +0.037 | same |

### Person-size sensitivity (test, macro-F1, mean over seeds)

| Person height | n | Keypoint | RGB | Fusion |
|---|---|---|---|---|
| < 50 px | 899 | 0.327 | 0.757 | 0.732 |
| 50–100 px | 1,339 | 0.708 | 0.855 | 0.869 |
| 100–200 px | 1,369 | 0.706 | 0.834 | 0.855 |
| ≥ 200 px | 1,856 | 0.759 | 0.859 | 0.881 |

Below 50 px the skeleton fails and the fixed fusion weight makes fusion 0.025 *worse* than RGB alone.

### Temporal shortcut and real-track degradation (keypoint W32, validation)

| Probe | Macro-F1 | Source |
|---|---|---|
| Original windows | 0.724 | [p1-thinning-study-v2.md](docs/results/p1-thinning-study-v2.md) |
| Every step filled with the nearest pose (`pad_full`, as in deployment) | **0.399** (pick_up acc. 0.715 → 0.006; put_down 0.711 → 0.087) | same |
| Rule that only counts posed steps, no skeleton | 0.276 (chance 0.125) | [p1-final-results.md §4](docs/results/p1-final-results.md) |
| MEVA boxes → Team 1's tracks (64 windows a track follows) | 0.740 → **0.502** (drop CI 0.070–0.369) | [p1-final-results.md §5](docs/results/p1-final-results.md) |

The keypoint test score therefore overstates deployment accuracy. Team 1's detector finds 60% of
MEVA's labelled people (34% under 50 px).

### Ownership

Synthetic test (seed 2, 200 scenes, scored once); MEVA agreement on validation (chance 11.1%).
Source: [team2-ownership.md](docs/results/team2-ownership.md).

| Model | Synthetic owner acc. | Synthetic state acc. | Time to correct owner | MEVA agreement (val) |
|---|---|---|---|---|
| Nearest person | 44.0% | 31.8% | 0.1 s | 46.9% |
| Rules (baseline) | 63.7% | 58.9% | 2.1 s | 54.3% |
| Logistic regression | 73.9% | 63.5% | 0.6 s | 59.8% |
| Gradient boosting | 79.0% | 66.7% | 0.6 s | 62.4% |
| MLP | 74.5% | 65.3% | 0.8 s | 51.6% |
| GRU | 80.0% | 69.4% | 0.5 s | 61.2% |
| LSTM | 79.9% | **70.1%** | 0.5 s | 59.4% |
| **Pair transformer** | **81.3%** | **70.4%** | 0.5 s | **66.0%** |

Switch hold (validation): the transformer alone raises 675 handoffs on MEVA val (F1 0.21); with
threshold 0.3 and a 0.5 s hold, 203 (F1 0.43, rules 0.38), at a MEVA agreement of 58.6%.

### Events

| Evaluation | Data | Result | Source |
|---|---|---|---|
| Synthetic scenarios, all 7 indicators | generated scenes with scripted truth | micro-F1 0.84 | [p1-final-results.md §6](docs/results/p1-final-results.md) |
| D5, held out | 8 golden clips, 11 labelled events, MEVA's boxes | 0 / 11 found; 5 FP (rules), 17 FP (transformer); 9 of 11 events not evaluable (object boxed ≤ 23% of the interval) | [p1-golden-events.md](docs/results/p1-golden-events.md) |
| D6, held out | same clips, Team 1's tracks | rules: 1 TP, 70 FP, 10 FN, **F1 0.024**; transformer: 0 TP, 170 FP, **F1 0.000** | same |
| D6 with RGB fusion | same | identical events and P/R/F1; only evidence values change | same |

Team 2 stage alone (300 s clip, laptop CPU): 15× real time with transformer + W32, 22× with rules +
W32, 203× with rules alone. Perception, the dominant cost, is not included.

## Repository structure

| Path | What |
|---|---|
| `contracts/` | Pydantic schemas, validator and sample files for `tracks.jsonl`, `ownership.jsonl`, `events.jsonl` |
| `configs/` | Every threshold and setting as YAML: `perception.yaml` (pipeline), `detector/`, `reid/`, `tracking/`, `active_learning/`, `labeling/`, `indicators.yaml` (events), `ownership/`, `actions/`, `zones/` |
| `perception/` | Team 1: `labeling/` (SAM 3 pseudo-labels, golden sets), `detector/` (RF-DETR training), `active_learning/`, `privacy/` (head blur), `reid/` (OSNet, DINOv2), `tracking/` (ByteTrack, stitching, golden B evaluation), `run.py` (video → `tracks.jsonl`) |
| `behavior/` | Team 2: `actions/` (pose, ST-GCN, MViTv2-S, Qwen3-VL, fusion, studies), `ownership/` (features, synthetic scenes, rules and learned models), `events/` (7 indicators), `run.py` (tracks → ownership and events) |
| `serving/` | `pipeline/` (end-to-end runner and video rendering), `api/` + `dashboard/` (upload service), `deploy/` (AWS: Docker, Terraform, scripts) |
| `evaluation/` | Metrics and scorers: `common/`, `team1/` (detection mAP, tracking IDF1/HOTA, missed heads), `team2/` (action reports, ownership, event scoring, golden D5/D6), `e2e/` |
| `data/` | Download scripts and split ID lists only (`splits/`: train/val/test clip lists, golden set lists) |
| `notebooks/` | Thin Colab/Kaggle drivers that install the repo and call its modules (`team1/`, `team2/`) |
| `docs/` | `results/` (one page per result, with commits), `decisions/` (decision log), labeling guides, scope |
| `reports/` | LaTeX reports: `progress-checkin/`, `final-team1/`, `final-team2/` |
| `tests/` | pytest, CPU only, no downloads |

## Installation

Python 3.11 or newer. Tested on macOS (Apple silicon, CPU/MPS), Ubuntu with CUDA 12.6 (AWS
g4dn), Windows 11 (CPU, behaviour stage), Colab and Kaggle T4.

With [uv](https://docs.astral.sh/uv/) (recommended, uses the exact versions in `uv.lock`):

```bash
git clone https://github.com/Ahmad-Zeid/Privacy-Preserving-Intelligent-Video-Analytics.git
cd Privacy-Preserving-Intelligent-Video-Analytics
uv sync --extra perception --extra serving --extra tracking --extra behavior   # everything
make check                                                                     # lint + tests (CPU)
```

| Extra | Needed for |
|---|---|
| `behavior` | Team 2: actions, ownership models, events (torch, OpenCV) |
| `perception`, `tracking` | Team 1: detection, pose, head blur, tracking, re-ID |
| `serving` | API and dashboard (FastAPI, uvicorn) |

For the behaviour stage only, `uv sync --extra behavior` is enough. With pip:
`pip install -r requirements.txt`. This file pins every package version. It is generated from
`uv.lock` with `uv export --frozen --all-extras --no-dev --no-hashes --no-emit-project -o requirements.txt`.
Key versions: torch 2.15.0, rfdetr 1.12.1, rtmlib 0.0.16, trackers 2.7.0, supervision 0.32.0.

**CPU vs GPU.**

| Runs on a laptop CPU | Needs a GPU (we used Kaggle/Colab T4, AWS T4/L40S) |
|---|---|
| Behaviour stage on any `tracks.jsonl` (ST-GCN inference, ownership, events, fusion from a score file) | Training: detector, re-ID, ST-GCN, MViTv2-S, ownership models at scale |
| All scoring and report scripts from saved predictions | MViTv2-S RGB inference (`rgb_runtime.py`), Qwen3-VL |
| Tests (`make check`) | Perception on raw video at practical speed (0.87 frames/s on a 2-vCPU server) |

## Trained models and data

**Trained models** are too large for git. They are in the shared Drive folder
[`faceblind-va-release`](https://drive.google.com/drive/folders/1VEpCwvwIcafncTj2NAKguGq_CuGjZ2_i)
(`models/`; access is granted by the project team). Download them into `models/` (ignored by git)
and check each file with `shasum -a 256 <file>` (PowerShell: `Get-FileHash <file> -Algorithm SHA256`).

| File | Model | SHA-256 | Environment variable |
|---|---|---|---|
| `detector-rfdetr-m-pipeline-final-v1-s0.pth` | RF-DETR-M distilled from SAM 3 (Team 1) | `5c7b1b2d3b02…` | `FACEBLIND_DETECTOR_WEIGHTS` |
| `reid-dinov2-vits14-mevid-blur-s0.pth` | DINOv2 ViT-S/14 fine-tuned on MEVID, heads blurred (Team 1) | `accab1997f58…` | `FACEBLIND_REID_WEIGHTS` |
| `ownership-transformer-s0.pt` | Ownership pair transformer, seed 0 (P3) | `cc3e8fd14c22ebc73c542bf8af77c665ebbf795416e64c52a995da4989a16dd3` | `FACEBLIND_OWNERSHIP_MODEL` |
| `actions-keypoint-W32-s0.pt` | Keypoint ST-GCN W32, seed 0 (P1) | `4e99f121678defe58e875b9ef5c9223bec1fa18dfd22c54f8e226ac8c77c1e06` | `FACEBLIND_ACTIONS_MODEL` |

If a variable is not set, the end-to-end pipeline falls back to the public COCO RF-DETR, frozen
DINOv2, the ownership model in [`configs/ownership/pipeline.yaml`](configs/ownership/pipeline.yaml)
(rules if that file is missing) and no action model. `run.json` records which file, and which hash,
each stage actually used.

Research checkpoints and run folders (not in the release folder; on the team Drive): ST-GCN seeds 0–2
`runs/study-v2/rtmpose-m-v2/W32-s{0,1,2}/best.pt`; P2's MViTv2-S `runs/p2-rgb-actions-mariam/best.pt`
with its `val_probs.npz` and `test_probs.npz`; the held-out test run
`results/p1-independent/20261214-075550/`. Hashes and provenance:
[p1-traceability.md](docs/results/p1-traceability.md) and
[p1-pipeline-execution-guide.md](docs/results/p1-pipeline-execution-guide.md).

**Data:**

- **MEVA** (CC BY 4.0) is public at `s3://mevadata-public-01` and needs no login. Download the
  clips listed in `data/splits/` with `python data/scripts/download_meva.py` (see
  [data/README.md](data/README.md)). Team 2's action windows: `data/scripts/make_split.py`,
  `build_manifest.py` and `extract_clips.py` (split v2, manifest SHA-256 `69ff8212…`).
- **MEVID** (CC BY 4.0) is available from
  [Kitware's MEVID page](https://github.com/Kitware/MEVID); `perception/reid/mevid.py` describes the
  expected layout.
- **Our hand-labeled test sets** are in the same Drive folder, under `labels/`:
  - golden A: COCO annotations of 100 MEVA test frames. The frames themselves are listed in
    `data/splits/golden_detection_frames.csv`.
  - golden B: MOTChallenge ground truth for 6 ten-second windows, listed in
    `data/splits/golden_tracking_windows.csv`.
  - golden events (Team 2): 11 events on 8 held-out clips, labelled with
    [team2_golden_events_guide.md](docs/labeling/team2_golden_events_guide.md).

We recorded no footage of our own.

## Run the system

Commands are shown for bash; in PowerShell replace `export X=...` with `$env:X = "..."` and the
trailing `\` with a backtick. `uv run` works the same on every platform.

### 1. End-to-end on a raw video (needs all four models; GPU recommended)

```bash
export FACEBLIND_DETECTOR_WEIGHTS=models/detector-rfdetr-m-pipeline-final-v1-s0.pth
export FACEBLIND_REID_WEIGHTS=models/reid-dinov2-vits14-mevid-blur-s0.pth
export FACEBLIND_OWNERSHIP_MODEL=models/ownership-transformer-s0.pt
export FACEBLIND_ACTIONS_MODEL=models/actions-keypoint-W32-s0.pt
uv run python -m serving.pipeline.run path/to/clip.avi --out-dir outputs/clip --start 180 --end 240
```

This writes `tracks.jsonl`, `ownership.jsonl`, `events.jsonl`, `blurred.mp4`, `annotated.mp4` and
`run.json` (timings and model hashes). Every JSONL file is validated against `contracts/`. Add
`--zones configs/zones/<camera>.yaml` for the zone indicators. Our demonstration clip is MEVA
`2018-03-15.15-15-00.15-20-00.bus.G331`, 180–240 s: a woman leaves her bag, walks away twice and
comes back. On an Apple M5 laptop the run takes about 3 minutes.

Perception only (video → `tracks.jsonl`):
`uv run python -m perception.run VIDEO --out tracks.jsonl`.

### 2. Behaviour stage on a `tracks.jsonl` (CPU)

ST-GCN action evidence, ownership and the seven indicators:

```bash
uv run python -m behavior.run TRACKS.jsonl --out-dir outputs/pred \
    --actions-model models/actions-keypoint-W32-s0.pt \
    --ownership-model models/ownership-transformer-s0.pt \
    --ownership-threshold 0.3 --ownership-switch-hold 0.5
```

- Rule-based ownership: `--ownership-model rules`.
- Zone indicators: `--zones configs/zones/<camera>.yaml` (MEVA cameras have no zone files; see
  [`configs/zones/example_cam.yaml`](configs/zones/example_cam.yaml)).
- Without `--ownership-model`, the model in `configs/ownership/pipeline.yaml` is used
  (`outputs/ownership_models/transformer-s0/model.pt`), or the rules if that file is missing.
- Outputs: `ownership.jsonl`, `events.jsonl`; check them with
  `uv run python -m contracts.validate events outputs/pred/events.jsonl`.

### 3. RGB inference and late fusion

Per-person MViTv2-S scores on the head-blurred crops (GPU recommended; needs P2's checkpoint):

```bash
uv run python -m behavior.actions.rgb_runtime TRACKS.jsonl --video VIDEO \
    --checkpoint runs/p2-rgb-actions-mariam/best.pt --out rgb_scores.jsonl --device cuda
```

Late fusion (w = 0.5 from `configs/actions/p1_final.yaml`) inside the behaviour stage:

```bash
uv run python -m behavior.run TRACKS.jsonl --out-dir outputs/fused \
    --actions-model models/actions-keypoint-W32-s0.pt --rgb-scores rgb_scores.jsonl
```

`rgb_scores.jsonl` has one line per person and window: `{"track_id": 3, "t": 12.4, "probs": {...}}`.
Fusion changes the evidence attached to events, never which events fire.

### 4. Offline synthetic demonstration (CPU, no dataset, no cloud services)

P3's generator writes a new scene with exact ownership truth in Team 1's track format; any seed
gives a new input.

```bash
uv run python -m behavior.ownership.synthetic --n 1 --seed 7 --out-dir outputs/demo/scene
uv run python -m contracts.validate tracks outputs/demo/scene/syn-7-00000/tracks.jsonl
uv run python -m behavior.run outputs/demo/scene/syn-7-00000/tracks.jsonl --out-dir outputs/demo/rules \
    --actions-model models/actions-keypoint-W32-s0.pt --ownership-model rules
uv run python -m behavior.run outputs/demo/scene/syn-7-00000/tracks.jsonl --out-dir outputs/demo/learned \
    --actions-model models/actions-keypoint-W32-s0.pt --ownership-model models/ownership-transformer-s0.pt \
    --ownership-threshold 0.3 --ownership-switch-hold 0.5
uv run python -m behavior.run outputs/demo/scene/syn-7-00000/tracks.jsonl --out-dir outputs/demo/zones \
    --zones configs/zones/synthetic_scenes.yaml --ownership-model rules
uv run python -m evaluation.team2.score --true-events contracts/fixtures/events.sample.jsonl \
    --pred-events outputs/demo/learned/events.jsonl \
    --true-ownership outputs/demo/scene/syn-7-00000/true_ownership.jsonl \
    --pred-ownership outputs/demo/learned/ownership.jsonl
```

Expected for seed 7 (checked on Windows 11, CPU): rules 4 events, transformer 5 events, zones 13
events; transformer owner accuracy 0.9662. Synthetic scenes carry ownership truth but no event
truth, so only the ownership scores are meaningful (the scorer warns about this).

### 5. Web application

```bash
uv run python -m serving.api      # dashboard at http://127.0.0.1:8000/ (configs/serving.yaml)
```

The API runs the same end-to-end pipeline per upload (set the model variables first). The AWS
deployment is described in [serving/deploy/README.md](serving/deploy/README.md): one EC2 server that
stops itself after an idle hour, so it is not a permanently available service.

### 6. Tests

```bash
make check                       # ruff + pytest
uv run python -m pytest -q       # tests only: CPU, no downloads
```

On Windows, 9 of Team 1's detector and speed-test tests create symbolic links and fail with
`WinError 1314` unless Developer Mode (or an administrator shell) allows symlinks; the rest of the
suite passes (checked 2026-12-15: 674 passed, 26 skipped, 9 failed for this reason).

## Reproduce the results

Each command writes a `metrics.json` (or JSON report) with the git commit, configuration, data
version, seed and scores. [`docs/results/`](docs/results) explains each result, with the commit that
produced it. [`docs/decisions/`](docs/decisions/README.md) explains why each design choice was made.

### Team 1

Training needs a GPU (we used Colab/Kaggle T4 and an AWS L40S). Evaluation runs on a laptop.
Notebooks in [`notebooks/team1/`](notebooks/team1) run the same commands on Colab.

| Result (report table) | Command | Notebook |
|---|---|---|
| SAM 3 pseudo-labels | `python -m perception.labeling.sam3_labels` with `configs/labeling/sam3_pseudo_v1.yaml` | `wh-rfdetr-pseudolabel.ipynb` |
| Detector training + golden A mAP (Table 1) | `python -m perception.detector.final_run {prepare,train,score} --config configs/detector/rfdetr_m_pipeline_final.yaml --data-root DATA --drive RUNS`; scoring `evaluation/team1/detection_map.py` with `configs/detector/golden_A_scoring.yaml` | `wh-rfdetr-pseudolabel.ipynb` |
| Active learning (Table 2) | `perception/active_learning/` with `configs/active_learning/al_v1.yaml` ([README](perception/active_learning/README.md)) | `ns-active-learning.ipynb` |
| Missed heads (Table 3) | `python -m perception.privacy.eval_missed_heads --config configs/privacy/missed_heads.yaml --dataset-dir GOLDEN_A --split test --out-dir runs/missed-heads` | – |
| OSNet re-ID (Table 4) | `python -m perception.reid.train_osnet --config configs/reid/osnet_mevid.yaml --data-root MEVID --out-dir runs/osnet-s0` | `rw-reid-osnet.ipynb` |
| DINOv2 re-ID (Table 4) | `python -m perception.reid.train_dinov2 --config configs/reid/dinov2_vits14_mevid_blur.yaml --data-root MEVID --out-dir runs/dinov2-s0`; frozen: `python -m perception.reid.eval_dinov2 --config configs/reid/dinov2_vits14_frozen.yaml ...` | `az-reid-dinov2.ipynb` |
| Tracking ablation (Table 5) | `python -m perception.tracking.eval_golden_b --gt-root GOLDEN_B/ground_truth --videos-dir MEVA --out-dir runs/golden-b --finetuned-weights REID.pth` (one row per variant in `configs/tracking/golden_b_variants.yaml`) | – |
| Simulated outages (Table 6) | the same command with `--reentry-gap-s 10` | – |

### Team 2

`DATA` is the data root on the team Drive (manifests, poses, clips, run folders). Rows marked
**saved** recompute the reported numbers from saved predictions on a CPU in seconds; **GPU** rows
retrain. Kaggle drivers are in [`notebooks/team2/`](notebooks/team2).

| Result | Command | Needs |
|---|---|---|
| Pose extraction (P1) | `python -m behavior.actions.pose_extract DATA/manifests/meva_windows_v2.jsonl --data-root DATA --out-dir DATA/poses/rtmpose-m-v2` | GPU, MEVA |
| ST-GCN training, per seed (P1) | `python -m behavior.actions.train --config configs/actions/stgcn_pose.yaml --pose-dir DATA/poses/rtmpose-m-v2 --out-dir runs/W32-s0 --seed 0` | GPU |
| Window and thinning study (P1) | `behavior/actions/window_study.py`, `thinning.py` with `configs/actions/thinning_study_v2.yaml` ([details](docs/results/p1-thinning-study-v2.md)) | GPU |
| MViTv2-S training, blur and data-size ablations (P2) | `python -m behavior.actions.mvit_train --clips CLIPS --out RUN --blur team1 --epochs 8` (`--blur off`, `--train-fraction 0.35` for the ablations) | GPU |
| Qwen3-VL baseline (P2) | `python -m behavior.actions.qwen_actions --help` | GPU |
| Ownership models (P3) | `python -m behavior.ownership.meva_pairs --ann-root ANN --split train`; then `python -m behavior.ownership.train --kind {mlp,gru,lstm,transformer}` or `python -m behavior.ownership.classic --kind {logreg,gbm}` (`configs/ownership/learned.yaml`) | CPU/GPU |
| Ownership evaluation (P3) | `python -m evaluation.team2.ownership_eval --model learned --ckpt MODEL.pt --meva-dir PAIRS_VAL` | CPU |
| Validation comparison and fusion weight (P1) | `python -m behavior.actions.val_compare --manifest DATA/manifests/meva_windows_v2.jsonl --study DATA/runs/study-v2/rtmpose-m-v2 --p2 mvitv2_s=DATA/runs/p2-rgb-actions-mariam --out OUT --figures` | saved |
| Held-out test tables and figures (P1) | `python -m evaluation.team2.p1_test_report --run runs/p1-independent/20261214-075550 --val-compare val_compare.json --val-numbers p1_final_numbers.json --out OUT --figures OUT/figures` | saved |
| Matched 400-window comparison | `python -m behavior.actions.subset_compare --final RUN --p2 P2 --qwen QWEN --manifest MANIFEST --out OUT` | saved |
| Data-size ablation check (P2) | `python -m evaluation.team2.p2_data_size --root DATA --out OUT --figure` | saved |
| Synthetic event scenarios | `python -m evaluation.team2.event_scenarios --out OUT` | CPU |
| Real-track degradation | `python -m evaluation.team2.track_shift --pred-tracks TEAM1 --gt-tracks GT --model W32.pt --out OUT --figures` | CPU |
| Golden events D5 / D6 | `python -m evaluation.team2.golden_audit ...`, then `python -m evaluation.team2.golden_eval --truth L.jsonl --clips CLIPS.txt --ann-dir ANN --out OUT [--pred-tracks TEAM1 --actions-model W32.pt]`; analysis `golden_d6_analysis.py` | CPU |
| Every P1 number and figure | `python -m evaluation.team2.p1_final_figures --help` | saved |

The held-out test (`behavior.actions.final_eval`, Kaggle driver `hz-p1-kaggle.ipynb`) was run once on
2026-12-14 and must not be rerun for selection; its saved outputs are the source of every test
number. Stage-by-stage guide with the verification record:
[p1-pipeline-execution-guide.md](docs/results/p1-pipeline-execution-guide.md).

## Limitations and ethics

- **Face-blind is not anonymous.** Gait, body shape, clothing and context can still identify a
  person; the RGB stream sees clothing, and 7.5% of heads are still visible after blurring. Outputs
  and footage need access control and retention limits.
- **Annotation-timing shortcut.** MEVA boxes people only during the labelled activity, so window
  fill patterns leak the class. Keypoint scores fall from 0.724 to 0.399 when windows are full, as in
  deployment; test numbers overstate deployment accuracy.
- **Real-world event detection is poor.** On Team 1's tracks of 8 held-out clips, rules find 1 of 11
  events with 70 false positives (F1 0.024); the transformer finds none (170 false positives). Only
  11 labelled events, by one annotator.
- **Small people.** Below 50 px the skeleton model reaches 0.327 macro-F1, and fixed-weight fusion is
  worse than RGB alone.
- **Track fragmentation and ownership instability.** Fragmented bag tracks in crowds cause false
  abandoned/unattended alerts and owner switches. The switch hold reduces but does not remove this.
- **Zone indicators are verified on synthetic scenes only**: there are no zone files for MEVA cameras.
- **Held-out evaluation status.** Team 2's action test was scored once as P1's independent evaluation
  while decision [0010](docs/decisions/0010-team2-action-test-eligibility.md) was still Proposed
  ([protocol](docs/results/p1-independent-evaluation.md)); the RGB model is one run, one seed.
- **Deployment and integration.** The end-to-end pipeline is slower than real time (about 3.2 min
  per video-minute on a T4). RGB fusion is not in the served pipeline. MEVA has almost no labels
  for abandoned or unattended objects, so those alerts on real video are largely unscored.

## Documentation

| Topic | Link |
|---|---|
| Project scope and team split | [project-scope.md](docs/project-scope.md), [team-split-plan.md](docs/team-split-plan.md), [decision 0001](docs/decisions/0001-pipeline-team-split.md), [decision 0007](docs/decisions/0007-team1-work-split.md) |
| Interface between the teams | [`contracts/`](contracts), [team2-required-tracks.md](docs/integration/team2-required-tracks.md) |
| Team 1 report | [`reports/final-team1/`](reports/final-team1) |
| Team 2 report | [`reports/final-team2/`](reports/final-team2) (LaTeX source, vector figures, [number traceability](reports/final-team2/TRACEABILITY.md)) |
| P1 results, design and traceability | [p1-final-results.md](docs/results/p1-final-results.md), [p1-design-keypoint-action-model.md](docs/results/p1-design-keypoint-action-model.md), [p1-traceability.md](docs/results/p1-traceability.md), [p1.0-meva-action-data.md](docs/results/p1.0-meva-action-data.md) |
| P1 studies | [p1-thinning-study-v2.md](docs/results/p1-thinning-study-v2.md), [p1-val-comparison.md](docs/results/p1-val-comparison.md), [p1-real-data-validation.md](docs/results/p1-real-data-validation.md), [p1-golden-events.md](docs/results/p1-golden-events.md) |
| Held-out protocol | [p1-independent-evaluation.md](docs/results/p1-independent-evaluation.md), [p1-independent-launches.md](docs/results/p1-independent-launches.md) |
| P2 and P3 results | [p2-mvit-actions.md](docs/results/p2-mvit-actions.md), [team2-ownership.md](docs/results/team2-ownership.md) |
| Execution guides | [p1-pipeline-execution-guide.md](docs/results/p1-pipeline-execution-guide.md), [serving/deploy/README.md](serving/deploy/README.md), [data/README.md](data/README.md), [notebooks/team2/README.md](notebooks/team2/README.md) |
| Labeling guides | [golden detection](docs/labeling/golden_detection_guide.md), [golden tracking](docs/labeling/golden_tracking_guide.md), [Team 2 golden events](docs/labeling/team2_golden_events_guide.md) |
| Figures | P1 figures are kept out of git here (CI blocks images); see [docs/results/figures/README.md](docs/results/figures/README.md). They are committed in the [Team 2 repository](https://github.com/HananZ29/faceblind-va-team2/tree/main/docs/results/figures) |
| Team 2 standalone repository and quickstart | [faceblind-va-team2](https://github.com/HananZ29/faceblind-va-team2) ([QUICKSTART.md](https://github.com/HananZ29/faceblind-va-team2/blob/main/QUICKSTART.md)) |
| Decision log | [docs/decisions/](docs/decisions/README.md) |

## Contributions, AI use and credits

**Team 1:** Ward Hashish, Nour Sakr, Rozan Wehbe, Ahmad Zeid. Full contribution statement in the
Team 1 report ([`reports/final-team1/main.tex`](reports/final-team1/main.tex), *Contribution
Statement*).

**Team 2:** full contribution statement in the Team 2 report
([`reports/final-team2/main.tex`](reports/final-team2/main.tex), Appendix A).

- **Hanan Zoueihed (P1):** pose extraction, ST-GCN, window, shortcut and person-size studies, late
  fusion, statistical evaluation, event engine, pipeline integration, synthetic/D5/D6 evaluations.
- **Mariam Sonji (P2):** MEVA split and manifest, MViTv2-S with head blur, blur and data-size
  ablations, Qwen3-VL baseline, golden event labels, runtime RGB scores.
- **Tia Charaf (P3):** pair features, synthetic ownership scenes, rules and learned ownership models,
  ownership metrics, switch hold, event scoring.

**Use of generative AI.** Team 1's statement is in its report (*AI Use Statement*): Claude, Claude
Code and Codex helped with research, code and editing; the team chose the methods and checked the
results. Team 2's statements, as in its report (Appendix B):

- **Hanan Zoueihed (P1).** Claude Code (Anthropic) was used throughout P1's work as a coding assistant under the my direction
- **Mariam Sonji (P2).** I used Anthropic's Claude as a coding help throughout the project, directing it and reviewing any code it has written.
- **Tia Charaf (P3).** I worked with Claude Anthropic as an assistant in coding, all under my supervision

**Development.** `make setup` installs the environment and pre-commit hooks; `make check` runs the
linter and the tests, as CI does on every pull request.

**Data and model licenses.**

- Data: [MEVA](https://mevadata.org) and [MEVID](https://github.com/Kitware/MEVID) (CC BY 4.0).
- Models:
  - RF-DETR N–L (Apache 2.0)
  - SAM 3 (SAM License), used offline as a labeling teacher only
  - DINOv2 (Apache 2.0)
  - OSNet, ported from torchreid (MIT)
  - RTMPose via rtmlib (Apache 2.0)
  - ByteTrack via Roboflow `trackers` (Apache 2.0)
  - ST-GCN (Yan et al., AAAI 2018), re-implemented and trained from scratch
  - MViTv2-S with Kinetics-400 weights, torchvision (BSD-3)
  - Qwen3-VL-4B (Apache 2.0), zero-shot baseline only
- License choices: [decision 0004](docs/decisions/0004-model-and-dataset-licenses.md).
