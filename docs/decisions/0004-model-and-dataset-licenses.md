# 0004 — Model and dataset licenses

- **Status:** Accepted
- **Date:** 2026-11-10 (verified during planning; recorded 2026-11-21)
- **Deciders:** all 7
- **Affects:** joint

## Decision
**Forbidden:** Ultralytics YOLO (AGPL-3.0); VideoMAE weights (CC BY-NC 4.0); RF-DETR XL/2XL (PML 1.0);
Market-1501, MSMT17, DukeMTMC (collected without consent / withdrawn); VIRAT, AVA, ABODA; MEVA
`drop-4-hadcv22` (reserved for a NIST leaderboard).

**Allowed:** SAM 3 / 3.1 (SAM License: credit, no military/ITAR use), RF-DETR N–L (Apache 2.0),
supervision/ByteTrack (MIT), rtmlib/RTMPose (Apache 2.0), YuNet (MIT), torchreid/OSNet (MIT), DINOv2,
MViTv2-S via torchvision (BSD-3), Qwen3-VL (Apache 2.0), CVAT self-hosted (MIT), TrackEval (MIT),
MEVA (CC BY 4.0, credit required), MEVID.

## Consequences
Any new model or dataset needs its license stated in the PR. Details and sources:
`docs/background/planning-notes-2026-11-10.md` §6–7.
