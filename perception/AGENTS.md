# perception/ — Team 1 (Video AI & System Integration)

Owners: `@Ahmad-Zeid` `@wardhashish` `@nour-sakr` `@rozanwehbe`. Root rules in `/AGENTS.md` still apply.

**Job:** raw video → face-blind tracks of people and objects → `tracks.jsonl` (schema:
`contracts/schemas.py::TracksFrame`). Team 2 depends on this file; never break its format.

**Research question:** how little human labeling, and how little identity information, does it take to
get reliable tracks in a new scene?

| Subfolder | Content |
|---|---|
| `labeling/` | SAM 3 (or 3.1) offline pre-labels → CVAT import/export → active-learning frame selection (random / least-confident / teacher–student disagreement); labeling-time measurement |
| `detector/` | RF-DETR S/M training and eval. Regimes: COCO zero-shot, raw SAM 3 pseudo-labels, human-corrected AL frames (3 rounds × 3 strategies × 3 seeds) |
| `privacy/` | Head blur: RTMPose head keypoints + YuNet boxes → blur. Runs **before** every downstream model |
| `tracking/` | ByteTrack via `supervision`; appearance-aware variant using `reid/` embeddings; IDF1/HOTA via TrackEval |
| `reid/` | MEVID re-ID: frozen DINOv2 (baseline), OSNet (torchreid), fine-tuned DINOv2 ViT. Ablations: heads blurred vs not; same vs changed outfit |

**Pipeline order (must not change):** decode at 10 fps → detect → pose → **blur heads** → track + re-ID
→ write `tracks.jsonl`. Re-ID and anything else downstream only ever sees blurred crops.

**Known facts / gotchas** (add to this list via PR as you learn things):
- SAM 3 is gated on Hugging Face: each person requests access. Needs Python ≥ 3.12, PyTorch ≥ 2.7,
  CUDA ≥ 12.6. Video mode is memory-heavy: short chunks, lower resolution (560–728), frames on CPU.
  Fallback: Grounding DINO + SAM 2.1. CVAT's SAM 3 *video* tracking may not exist — run offline, import.
- AUB V100 (sm_70): install PyTorch **CUDA 12.6** wheels; 12.8+ builds dropped Volta.
- Kaggle: pick **T4**, not P100.
- MEVA only boxes people who are *in an activity* — don't train or score a general tracker on it.
- Re-ID across outfit changes is effectively unsolved (MEVID best ≈ 4% mAP changed-clothes). Scope:
  reconnect a person within one video, same outfit.
- RF-DETR: only N–L are Apache 2.0. Never XL/2XL. Never Ultralytics.
