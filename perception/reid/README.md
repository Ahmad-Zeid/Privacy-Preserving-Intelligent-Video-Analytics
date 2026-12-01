# reid/ — face-free person re-ID (P3 OSNet, P4 DINOv2)

**Question:** can we re-identify a person from their body and clothes alone, with the head blurred?
If blurring barely lowers re-ID accuracy, the tracker does not need faces (the privacy headline).

## What is here

| File | What |
|---|---|
| `mevid.py` | MEVID index: tracklets (image paths, person, outfit, camera) for train / query / gallery. Shared with P4 |
| `osnet.py` | OSNet x1.0, ported from torchreid (MIT) with identical layer names; loads torchreid's ImageNet weights (checked: same 567 tensors, same outputs) |
| `embedder.py` | The Team 1 re-ID interface: list of blurred crops → `(N, D)` L2-normalised embeddings |
| `train_osnet.py` | Train (softmax + batch-hard triplet, P×K batches) and score one config; writes `metrics.json` |
| `../../evaluation/team1/reid_metrics.py` | mAP and rank-k, standard / same-outfit / changed-outfit (MEVID protocol: same-camera matches ignored) |
| `../../configs/reid/` | `osnet_imagenet_frozen.yaml` (no training), `osnet_mevid.yaml` (heads visible), `osnet_mevid_blur.yaml` (heads blurred) |
| `../../notebooks/team1/rw-reid-osnet.ipynb` | Colab driver: download MEVID, run the three configs, print the table |

## Experiments (one seed first)

| Run | Trained on MEVID | Heads | Purpose |
|---|---|---|---|
| `osnet-imagenet-frozen` | no | visible | zero-training baseline |
| `osnet-mevid` | yes | visible | CNN result for the CNN vs transformer table |
| `osnet-mevid-blur` | yes | blurred (train and test) | privacy ablation |

Scores are per tracklet (mean of 8 frame embeddings). Report all three modes; same-outfit is the one
that matters for tracking within one video, changed-outfit is known to be near-unsolved (~4% mAP).

## Choices and known limits

- **Head blur on crops = top 25% of the crop**, same pixelate + Gaussian blur as the pipeline
  (`configs/perception.yaml` → `privacy.blur`). MEVID crops are tight person boxes, so this covers the
  head and some shoulder; it errs towards over-blurring, like the pipeline's no-keypoint fallback. A
  pose-based head box per crop is possible later if we want the exact pipeline behaviour.
- **Logging is a local `metrics.json`** (git commit, config, seed, dataset summary, scores), saved to
  Drive by the notebook. W&B sign-up is blocked from Lebanon (CoreWeave block page), so W&B is off.
- Training recipe follows torchreid's OSNet defaults (Adam/AMSGrad 1.5e-3, label smoothing,
  triplet margin 0.3, 256×128), shortened to 20 epochs to fit a free T4.
- MEVID data is MEVA (CC BY 4.0, credit Kitware and IARPA); the licence file ships in Kitware/MEVID.
