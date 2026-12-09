# perception/ — Team 1 (Video AI & System Integration)

Owners: `@Ahmad-Zeid` `@wardhashish` `@nour-sakr` `@rozanwehbe`. Root rules in `/AGENTS.md` still apply.

**Job:** raw video → face-blind tracks of people and objects → `tracks.jsonl` (schema:
`contracts/schemas.py::TracksFrame`). Team 2 depends on this file; never break its format.

**Research question:** how little human labeling, and how little identity information, does it take to
get reliable tracks in a new scene?

| Subfolder | Content |
|---|---|
| `labeling/` | SAM 3 (or 3.1) offline pre-labels → CVAT import/export → active-learning frame selection (random / least-confident / teacher–student disagreement); labeling-time measurement |
| `detector/` | RF-DETR S/M training and eval. Regimes: COCO zero-shot, raw SAM 3 pseudo-labels, human-corrected AL frames (3 rounds × 3 strategies; one seed first, more only for report results) |
| `privacy/` | Head blur: RTMPose head keypoints + YuNet boxes → blur. Runs **before** every downstream model |
| `tracking/` | ByteTrack via `supervision`; appearance-aware variant using `reid/` embeddings; IDF1/HOTA via TrackEval |
| `reid/` | MEVID re-ID: frozen DINOv2 (baseline), OSNet (torchreid), fine-tuned DINOv2 ViT. Ablations: heads blurred vs not; same vs changed outfit |

**Pipeline order (must not change):** decode at 10 fps → detect → pose → **blur heads** → track + re-ID
→ write `tracks.jsonl`. Re-ID and anything else downstream only ever sees blurred crops.

**Who owns what** (full plan, interfaces and weekly rhythm: `docs/decisions/0007-team1-work-split.md`).
This is the starting split and still flexible; expect roles and scope to shift as results come in.

| Role | Workstream | Models trained | Systems piece | Owner |
|---|---|---|---|---|
| P1 | Detection | RF-DETR on raw SAM 3 pseudo-labels (no human labels) | `serving/`: API, AWS, dashboard | `@wardhashish` |
| P2 | Detection | RF-DETR on active-learning frames (human-corrected) | `labeling/`: CVAT, golden test set, labeling time | `@nour-sakr` |
| P3 | Identity | OSNet on MEVID; heads-blurred vs. not | `privacy/`: head blur, missed-head rate | `@rozanwehbe` |
| P4 | Identity | Frozen → fine-tuned DINOv2 ViT; best embedding in the tracker | `tracking/`, `run.py`, `tracks.jsonl` | `@Ahmad-Zeid` |

**Team 1 interfaces** (change only with a PR note + a review from the other workstream):
detector = frame → `sv.Detections`; re-ID = list of blurred crops → `(N, D)` embeddings;
pipeline = video path + config → `tracks.jsonl`.

**Known facts / gotchas** (add to this list via PR as you learn things):
- SAM 3 is gated on Hugging Face: each person requests access. Needs Python ≥ 3.12, PyTorch ≥ 2.7,
  CUDA ≥ 12.6. Video mode is memory-heavy: short chunks, lower resolution (560–728), frames on CPU.
  Fallback: Grounding DINO + SAM 2.1. CVAT's SAM 3 *video* tracking may not exist — run offline, import.
- AUB V100 (sm_70): install PyTorch **CUDA 12.6** wheels; 12.8+ builds dropped Volta.
- Kaggle: pick **T4**, not P100.
- MEVA only boxes people who are *in an activity* — don't train or score a general tracker on it.
- MEVA gives a person a new track ID for each activity: person counts from its annotations are track counts, not people.
- MEVA types many bags as `other`, not `bag`, and writes types in lowercase (`person`, `bag`, `other`).
- No test clip has a MEVA abandon activity; the only `person_abandons_package` clip is in `detector_valid.txt`.
- Golden set A lives on the shared Drive; see data/README.md → Shared Drive layout.
- P1 detector fine-tuning: every run, number and lesson so far is in docs/results/p1-detector-finetuning.md.
- RF-DETR fine-tuned on fewer classes keeps COCO's *first* class rows, so no class starts from its own.
  Set `coco_start` in the detector config so each class starts from its own COCO row.
- RF-DETR remaps a Roboflow COCO folder's category ids to 0-based labels (`remap_category_ids=True`):
  label k (k-th category by id) trains class-layer row k; COCO's pretrained rows are COCO ids (person = 1).
  `coco_start` before Dec 9 2026 was off by one (each class started from the previous class's row).
- onnxruntime-gpu 1.32 needs CUDA 13 and silently runs on the CPU next to PyTorch cu126: the server pins 1.22.
- Re-ID across outfit changes is effectively unsolved (MEVID best ≈ 4% mAP changed-clothes). Scope:
  reconnect a person within one video, same outfit.
- RF-DETR: only N–L are Apache 2.0. Never XL/2XL. Never Ultralytics.
- SAM 3 runs through `transformers` (`Sam3Model`), already installed with the `perception` extra.
- A plain `uv sync` removes the model packages: use `uv sync --extra perception` (`make setup` is safe).
- macOS, `CERTIFICATE_VERIFY_FAILED` on a model download: run
  `export SSL_CERT_FILE="$(uv run python -c 'import certifi; print(certifi.where())')"` first.
- `GH_TOKEN` on Colab: GitHub's fine-grained tokens don't work for collaborators on a personal repo, so
  everyone except the repo owner needs a **classic** token with the `repo` scope.
- ByteTrack (`trackers` 2.7) returns a new track's first box with `tracker_id` -1; the ID comes with its 2nd box.
