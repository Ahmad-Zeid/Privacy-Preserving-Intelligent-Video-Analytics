# behavior/actions/: keypoint-only action model (Team 2, P1)

One-page design note and "why" note. Fill in the numbers as runs land in W&B (`faceblind-va`).

## Question
Can a model that sees **only body keypoints and the object's box, with no pixels at all**, recognise
MEVA person and object actions nearly as well as an RGB video model (P2's MViTv2-S)? If it can, that
is the privacy headline: appearance isn't needed.

## What we compare (same MEVA split, same class list)
| Model | Input | Owner |
|---|---|---|
| ST-GCN + object nodes (this folder) | RTMPose keypoints (17) + object box corners (2 nodes) | P1 |
| MViTv2-S fine-tuned from Kinetics | blurred RGB crop clip | P2 |
| Qwen3-VL zero-shot | blurred RGB crop clip + prompt | P2 |
| Late fusion (`fusion.py`) | weighted average of the two probability sets, weight chosen on val | P1 |

Ablation owned by P1: **accuracy by person height** (<100, 100–200, ≥200 px), because 2D pose gets
noisy on small people (PoseC3D, CVPR 2022) and MEVA actors are often under 100 px.

## Design choices and why
- **ST-GCN from scratch** (Yan et al., AAAI 2018): small, standard, and trains quickly on a T4. If
  week 2 has room, DeGCN (IEEE TIP 2024) is the stronger upgrade. The graph code is ours, so there's
  no mmcv/PySKL dependency.
- **Object box as 2 graph nodes linked to the wrists:** skeleton-only models do badly on object
  interactions (literature review §2). The box comes from tracks, not pixels, so the model is still
  appearance-free.
- **Same RTMPose model as Team 1** (`configs/perception.yaml`): training keypoints match the `kpts` in
  `tracks.jsonl` at test time.
- **Normalisation:** centre on the first frame's mid-hip and scale by median box height. Position and
  camera distance drop out; motion over the window stays.
- **Class-weighted loss:** MEVA has 5–750 examples per activity.

## How it runs
```
P2 manifest (windows.jsonl) ─► pose_extract.py ─► poses/*.npz ─► train.py ─► best.pt, metrics.json, *_probs.npz
                                                                                │
tracks.jsonl ─► predict.score_tracks ─► {person: [(t, probs)]} ─► event engine evidence (action:<class>)
```
Colab driver: `notebooks/team2/hz-pose.ipynb`.
Pipeline: `python -m behavior.run tracks.jsonl --out-dir out/ --actions-model best.pt`.

**Interface (frozen, see the work plan):** a track window (`windows.PoseWindow`) goes into
`predict.ActionModel`, which returns `{class: probability}`.

## Compute
Pose extraction: RTMPose-m on CPU/GPU, about 1–2 h for ~150 MEVA clips (run once, resumable).
Training: a few minutes per seed on a T4.

## Results (fill in; every number links to a W&B run)
| Model | Test macro-F1 | <100 px | 100–200 px | ≥200 px | W&B run |
|---|---|---|---|---|---|
| ST-GCN + object nodes | | | | | |
| ST-GCN, no object nodes (ablation) | | | | | |
| MViTv2-S (P2) | | | | | |
| Late fusion | | | | | |

## Open items
- Final class list and minimum examples per class: P2, from MEVA counts (`configs/actions/stgcn.yaml`
  has a provisional list).
- Confirm with Team 1 that `tracks.jsonl` keypoints always come from the RTMPose model in
  `configs/perception.yaml`.
