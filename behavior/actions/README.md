# behavior/actions/: keypoint action models (Team 2, P1)

One-page design note and "why" note. Fill in the results only from executed W&B runs
(`faceblind-va`). Audit and evidence: `docs/p1/`.

## Question
Can a model that sees **only body keypoints, no pixels**, recognise MEVA person and object actions
nearly as well as an RGB video model (P2's MViTv2-S)? If it can, that is the privacy headline:
appearance isn't needed.

## Experiments (same MEVA split, classes, windows and training settings)
| Run | Config | Input | Status |
|---|---|---|---|
| **ST-GCN Pose** (required) | `configs/actions/stgcn_pose.yaml` | 17 RTMPose joints | ready, blocked on P2 data |
| ST-GCN Pose + Object (extension) | `configs/actions/stgcn_pose_object.yaml` | 17 joints + 2 corner nodes of the nearest object box | ready, blocked on P2 data |
| MViTv2-S, Qwen3-VL (P2) | P2's configs | blurred RGB clips | P2 |
| Late fusion (`fusion.py`) | — | ST-GCN Pose + MViTv2-S probabilities; weight chosen on val | blocked on P2 predictions |

The two ST-GCN configs differ **only** in `run_name` and `data.object_nodes` (enforced by a test).
Each is trained from scratch, and the pose-only model's graph has 17 nodes, so no object information
can reach it.

P1's ablation is **accuracy by person size**: median person-box height (original video pixels) over
the evaluation window, with fixed bins <100, 100–200, ≥200 px. Each bin reports n, accuracy,
macro-F1 (when n ≥ 20) and its class support, so a gap can be checked against the class mix.

## Design choices and why
- **ST-GCN from scratch** (Yan et al., AAAI 2018), single "uniform" adjacency partition: small and
  quick on a T4. DeGCN (IEEE TIP 2024) is the upgrade if time allows.
- **One window builder for training and deployment** (`windows.build_window`): 32 grid points at
  10 fps (Team 1's `sample_fps`) from real timestamps. Dropped frames stay as gaps, so time is never
  squashed. Training windows sit inside the annotated activity (random in training, centred in
  evaluation); deployment scores the last 3.1 s every second. A parity test checks that both paths
  give identical tensors.
- **Same RTMPose model as Team 1** (`configs/perception.yaml`), same COCO-17 order, same 0.3
  keypoint threshold. Coordinates are original-video pixels, centred on the mid-hip and scaled by
  person height.
- **Object selection is label-free:** the nearest candidate box within 1.5 m of the person's feet
  (`windows.select_object`), the same function in training and deployment. The manifest must list
  *all* objects per frame (`object_candidates`); a manifest carrying the activity's own object
  (`object_boxes`) is refused, because that leaks the label.
  - Caveat: MEVA annotates objects mostly when they are in an activity, so `object_source:
    gt_all_objects` is still partly label-linked. Pose + Object results with it are reported as
    **"GT-object assisted"**. Only `object_source: detector` (Team 1's detector or tracks run on the
    same clips) counts as a deployment result. The pose-only model is unaffected.
- **Class-weighted cross-entropy** (inverse frequency from train only), and macro-F1 over the
  classes in y_true ∪ y_pred (as scikit-learn computes it).
- **Single-label softmax.** MEVA activities can overlap, so whether to go multi-label is P2's
  class-contract decision.

## How it runs
```
P2 manifest (windows.jsonl) ─► pose_extract.py ─► poses/*.npz ─► train.py ─► best.pt, metrics.json, *_probs.npz
                                                                                │
tracks.jsonl ─► predict.score_tracks ─► {person: [(t_end, probs)]} ─► event engine evidence (action:<class>)
```
Colab driver: `notebooks/team2/hz-pose.ipynb`. All commands: `docs/p1/evidence-report.md` §6.

## Results (fill in from executed runs only; every number links to a W&B run)
| Model | object_source | Test macro-F1 | <100 px | 100–200 px | ≥200 px | W&B run |
|---|---|---|---|---|---|---|
| ST-GCN Pose | — | | | | | |
| ST-GCN Pose + Object | detector | | | | | |
| MViTv2-S (P2) | — | | | | | |
| Late fusion | — | | | | | |
