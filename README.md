# Face-Blind Video Analytics (Airbus × AUB CMPS 364)

A proof-of-concept video analytics system for **unattended objects**, built **without facial
recognition**. From a recorded clip, it:

- detects people and bags;
- blurs every head before any other model sees the frame;
- tracks each person and bag with an ID that stays inside that video;
- links each bag to its owner;
- flags events: unattended or abandoned object, handoff, object taken by a non-owner, object left
  in a zone, restricted-zone entry, and loitering.

Built by two teams for the AUB course CMPS 364 (Advanced Machine Learning / Deep Learning, Fall 2026),
as an industry project with Airbus.

```
video ─► perception/ : detect (RF-DETR) → body keypoints (RTMPose) → BLUR HEADS → track + re-ID ─► tracks.jsonl
      ─► behavior/   : ownership, actions, event engine (configs/indicators.yaml)  ─► ownership.jsonl, events.jsonl
      ─► serving/    : one-command runner, upload API + dashboard (AWS)              ─► blurred, annotated video
```

| | Team 1: Video AI & System Integration | Team 2: Behavioral AI & Pattern Recognition |
|---|---|---|
| Members | Ward Hashish, Nour Sakr, Rozan Wehbe, Ahmad Zeid | Hanan Zoueihed, Tia Charaf, Mariam |
| Builds | detection, head blur, tracking, re-ID, API, dashboard | object-to-owner linking, action recognition, event engine |
| Code | [`perception/`](perception), [`serving/`](serving), [`evaluation/team1/`](evaluation/team1) | [`behavior/`](behavior), [`evaluation/team2/`](evaluation/team2) |
| Report | [`reports/final-team1/`](reports/final-team1) | see the Team 2 section below |

The teams connect only through three JSON Lines files, defined and validated in
[`contracts/`](contracts).

**Privacy rules** (enforced by CI, code review and the contracts): no face detection features, face
embeddings, emotion, demographic or appearance attributes. Head location is used only to blur it.
Track IDs are never linked across videos. No video, frames, labels or model weights are stored in git.

## Main results (Team 1)

All results are on hand-labeled test sets that no model trained on (decision
[0008](docs/decisions/0008-golden-test-set-sampling.md)).

| Component | Baseline | Ours | Details |
|---|---|---|---|
| Detection, golden A mAP | COCO RF-DETR-M: 0.437 | **0.521** after distillation from SAM 3, with no human labels (+0.085, 95% CI +0.034 to +0.131) | [p1-final-detector-results.md](docs/results/p1-final-detector-results.md) |
| Re-ID with heads blurred, MEVID mAP / rank-1 | frozen DINOv2: 2.7 / 5.1; OSNet: 16.7 / 39.6 | **fine-tuned DINOv2: 20.6 / 47.5** | [p4-reid-comparison.md](docs/results/p4-reid-comparison.md) |
| Heads left visible, golden A | 28.9% | **7.5%** | [p3-reid-head-blur.md](docs/results/p3-reid-head-blur.md) |
| Tracking, golden B IDF1, people / bags | ByteTrack: 86.5 / 4.0 | **91.6 / 74.3** | [p4-tracker.md](docs/results/p4-tracker.md) |
| Bag tracking through two simulated 10 s outages, IDF1 | previous tracker: 26.4 | **64.2** | [p4-tracker.md](docs/results/p4-tracker.md) |

## Repository structure

| Path | What |
|---|---|
| `contracts/` | Pydantic schemas, validator and sample files for `tracks.jsonl`, `ownership.jsonl`, `events.jsonl` |
| `configs/` | Every threshold and setting as YAML: `perception.yaml` (pipeline), `detector/`, `reid/`, `tracking/`, `active_learning/`, `labeling/`, `indicators.yaml` (events), `ownership/`, `actions/`, `zones/` |
| `perception/` | Team 1: `labeling/` (SAM 3 pseudo-labels, golden sets), `detector/` (RF-DETR training), `active_learning/`, `privacy/` (head blur), `reid/` (OSNet, DINOv2), `tracking/` (ByteTrack, stitching, golden B evaluation), `run.py` (video → `tracks.jsonl`) |
| `behavior/` | Team 2: `ownership/`, `actions/`, `events/`, `run.py` (tracks → ownership and events) |
| `serving/` | `pipeline/` (end-to-end runner and video rendering), `api/` + `dashboard/` (upload service), `deploy/` (AWS: Docker, Terraform, scripts) |
| `evaluation/` | Metrics and scorers: `common/`, `team1/` (detection mAP, tracking IDF1/HOTA, missed heads), `team2/`, `e2e/` |
| `data/` | Download scripts and split ID lists only (`splits/`: train/val/test clip lists, golden set lists) |
| `notebooks/` | Thin Colab/Kaggle drivers that install the repo and call its modules (`team1/`, `team2/`) |
| `docs/` | `results/` (one page per result, with commits), `decisions/` (decision log), `report/`, labeling guides, scope |
| `reports/` | LaTeX reports: `progress-checkin/`, `final-team1/` |
| `tests/` | pytest, CPU only, no downloads |

## Installation

Python 3.11 or newer. Tested on macOS (Apple silicon, CPU/MPS), Ubuntu with CUDA 12.6 (AWS
g4dn), Colab and Kaggle T4.

With [uv](https://docs.astral.sh/uv/) (recommended, uses the exact versions in `uv.lock`):

```bash
git clone https://github.com/Ahmad-Zeid/Privacy-Preserving-Intelligent-Video-Analytics.git
cd Privacy-Preserving-Intelligent-Video-Analytics
uv sync --extra perception --extra serving --extra tracking   # Team 1 pipeline; add --extra behavior for Team 2
make check                                                    # lint + tests (CPU, about a minute)
```

With pip: `pip install -r requirements.txt`. This file pins every package version. It is generated
from `uv.lock` with
`uv export --frozen --all-extras --no-dev --no-hashes --no-emit-project -o requirements.txt`.
Key versions: torch 2.15.0, rfdetr 1.12.1, rtmlib 0.0.16, trackers 2.7.0, supervision 0.32.0.

## Trained models and data

**Trained models** are too large for git. They are in the shared Drive folder
[`faceblind-va-release`](https://drive.google.com/drive/folders/1VEpCwvwIcafncTj2NAKguGq_CuGjZ2_i)
(`models/`). Download them anywhere and set one environment variable per model. Check each download
with `shasum -a 256 <file>`.

| File | Model | SHA-256 (first 12) | Environment variable |
|---|---|---|---|
| `detector-rfdetr-m-pipeline-final-v1-s0.pth` | RF-DETR-M distilled from SAM 3 (Team 1) | `5c7b1b2d3b02` | `FACEBLIND_DETECTOR_WEIGHTS` |
| `reid-dinov2-vits14-mevid-blur-s0.pth` | DINOv2 ViT-S/14 fine-tuned on MEVID, heads blurred (Team 1) | `accab1997f58` | `FACEBLIND_REID_WEIGHTS` |
| `ownership-transformer-s0.pt` | Ownership pair transformer (Team 2) | `cc3e8fd14c22` | `FACEBLIND_OWNERSHIP_MODEL` |
| `actions-keypoint-W32-s0.pt` | Keypoint action model (Team 2) | `4e99f121678d` | `FACEBLIND_ACTIONS_MODEL` |

If a variable is not set, the pipeline falls back to the public COCO RF-DETR, frozen DINOv2, the
rule-based ownership model and no action model. `run.json` records which file, and which hash,
each stage actually used.

**Data:**

- **MEVA** (CC BY 4.0) is public at `s3://mevadata-public-01` and needs no login. Download the
  clips listed in `data/splits/` with `python data/scripts/download_meva.py` (see
  [data/README.md](data/README.md)).
- **MEVID** (CC BY 4.0) is available from
  [Kitware's MEVID page](https://github.com/Kitware/MEVID); `perception/reid/mevid.py` describes the
  expected layout.
- **Our hand-labeled test sets** are in the same Drive folder, under `labels/`:
  - golden A: COCO annotations of 100 MEVA test frames. The frames themselves are listed in
    `data/splits/golden_detection_frames.csv`.
  - golden B: MOTChallenge ground truth for 6 ten-second windows, listed in
    `data/splits/golden_tracking_windows.csv`.

We recorded no footage of our own.

## Run the system on a clip

```bash
export FACEBLIND_DETECTOR_WEIGHTS=models/detector-rfdetr-m-pipeline-final-v1-s0.pth
export FACEBLIND_REID_WEIGHTS=models/reid-dinov2-vits14-mevid-blur-s0.pth
export FACEBLIND_OWNERSHIP_MODEL=models/ownership-transformer-s0.pt
export FACEBLIND_ACTIONS_MODEL=models/actions-keypoint-W32-s0.pt
uv run python -m serving.pipeline.run path/to/clip.avi --out-dir outputs/clip --start 180 --end 240
```

This writes `tracks.jsonl`, `ownership.jsonl`, `events.jsonl`, `blurred.mp4`, `annotated.mp4` and
`run.json` (timings and model hashes). Every JSONL file is validated against `contracts/`. Our
demonstration clip is MEVA `2018-03-15.15-15-00.15-20-00.bus.G331`, 180–240 s: a woman leaves her
bag, walks away twice and comes back. On an Apple M5 laptop the run takes about 3 minutes.
Perception only: `python -m perception.run VIDEO --out tracks.jsonl`. Upload service and
dashboard: [serving/deploy/README.md](serving/deploy/README.md).

## Reproduce Team 1's results

Each command writes a `metrics.json` with the git commit, configuration, data version, seed and
scores. Training needs a GPU (we used Colab/Kaggle T4 and an AWS L40S). Evaluation runs on a laptop.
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

[`docs/results/`](docs/results) explains each result, with the commit that produced it.
[`docs/decisions/`](docs/decisions/README.md) explains why each design choice was made.

## Team 2

Team 2 (ownership, actions, events): results and reproduction steps are in
[`docs/results/`](docs/results) (`p1-final-results.md`, `p2-mvit-actions.md`, `team2-ownership.md`,
`p1-golden-events.md`) and [`behavior/AGENTS.md`](behavior/AGENTS.md).
<!-- Team 2: add your main results table and reproduction commands here. -->

## Contributing

Read [AGENTS.md](AGENTS.md) for the shared rules and [CONTRIBUTING.md](CONTRIBUTING.md) for
branches, pull requests and the Colab workflow. Run `make check` before every pull request.

## Credits and licenses

- Data: [MEVA](https://mevadata.org) and [MEVID](https://github.com/Kitware/MEVID) (CC BY 4.0).
- Models:
  - RF-DETR N–L (Apache 2.0)
  - SAM 3 (SAM License), used offline as a labeling teacher only
  - DINOv2 (Apache 2.0)
  - OSNet, ported from torchreid (MIT)
  - RTMPose via rtmlib (Apache 2.0)
  - ByteTrack via Roboflow `trackers` (Apache 2.0)
- License choices: [decision 0004](docs/decisions/0004-model-and-dataset-licenses.md).
