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
| `dinov2.py` | P4: DINOv2 embedder (same interface as `OSNetEmbedder`): the CLS token of Meta's pretrained ViT, loaded with torch.hub (Apache 2.0) |
| `eval_dinov2.py` | P4: score a frozen DINOv2 on the MEVID test set with P3's loader, head blur and scoring; writes the same `metrics.json` |
| `../../configs/reid/dinov2_*.yaml` | P4: frozen ViT-S/14, heads visible and heads blurred |
| `../../notebooks/team1/az-reid-dinov2.ipynb` | P4 Colab driver: test images only, the two frozen runs, one table with the OSNet runs |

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
- Training recipe: **softmax only** (label smoothing 0.1), as torchreid trains OSNet by default; Adam/AMSGrad
  lr 3.5e-4, 2 warm-up epochs then cosine, 12 epochs, 8 frames per tracklet (~50k images/epoch, ~4.5 min
  on a free T4), 256×128, P16×K4 batches.
- **Why no triplet loss:** with softmax + batch-hard triplet (margin 0.3) the model collapsed in epoch 1 on
  MEVID, twice (Dec 2–3, at lr 1.5e-3 and 3.5e-4): every crop got the same embedding (`feat_std` → 0) and
  the loss sat at ln(104) + 0.3 = 4.9, i.e. the classifier guessing the class prior plus the bare margin.
  The code keeps `triplet_weight` as an option. Progress lines print `feat_std`; the run stops itself if
  it stays under 0.01 for 3 lines. Test scores every 3 epochs are for monitoring only, no model selection.
- `checkpoint.pth` is saved to Drive after every epoch; rerunning the same command resumes from it after
  a Colab disconnect (the data must be downloaded again).
- MEVID data is MEVA (CC BY 4.0, credit Kitware and IARPA); the licence file ships in Kitware/MEVID.
