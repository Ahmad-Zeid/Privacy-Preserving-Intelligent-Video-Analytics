# data/ — scripts only, never data

This folder holds **scripts and ID lists**, never media, datasets, labels or weights.

| Path | Content |
|---|---|
| `scripts/` | Download / selection scripts, e.g. pull chosen MEVA clips from `s3://mevadata-public-01` (`--no-sign-request`) into `$DATA_ROOT/meva/` |
| `splits/` | Train/val/test **ID lists** (clip or take IDs). The held-out staged test split is frozen; changing it needs a decision record |

Where the data actually lives: shared private Google Drive `faceblind-va/data/` (mounted at
`$DATA_ROOT`). Layout:

```
$DATA_ROOT/
├── meva/            # selected MEVA clips + KPF annotations (CC BY 4.0)
├── mevid/           # MEVID crops (Team 1 re-ID)
├── staged/          # our recordings — REAL FACES, never leave this Drive
│   ├── raw/
│   └── script_sheet.csv
└── labels/          # CVAT exports, pseudo-labels
```

Never use MEVA `drop-4-hadcv22`.

## Shared Drive layout

**Access.** The shared folder is `faceblind-va/` on Google Drive, shared with the 7 team members only
(ask Nour for access). Data lives in `faceblind-va/data/`; nothing from it goes into git
([decision 0003](../docs/decisions/0003-data-and-experiment-storage.md)).

**From Colab.** A shared folder appears under "Shared with me", so each person adds a shortcut to My
Drive once: right-click → Organize → Add shortcut. After mounting Drive, `DATA_ROOT` (as defined in
[CONTRIBUTING.md](../CONTRIBUTING.md)) points at `/content/drive/MyDrive/faceblind-va/data`.

**Golden set A** (`$DATA_ROOT/labels/golden_A/`; how it was made:
[golden detection guide](../docs/labeling/golden_detection_guide.md)):

```
labels/golden_A/
├── ground_truth/test/        # the answer key: 100 images + _annotations.coco.json;
│                             # pass ground_truth/ with split "test" to detection_map.py
├── cvat/                     # the raw CVAT exports (golden-scratch.json, golden-drafts.json)
├── frames/                   # ┐ SAM 3 drafts and run records
├── images*.zip, prelabels*_coco.json
├── manifest.csv, run.json, settings.json  # ┘
└── Golden_A_timing_log.xlsx  # labeling times
```

Other outputs go in their own folders next to it (e.g. `labels/sam3_pseudo_v4/`), never inside
`golden_A`.

**Rules.** Golden A is frozen test data: never train on it, never pick models with it, and don't edit
files inside `golden_A`.

**Frozen version.** SHA-256 of `golden_A/ground_truth/test/_annotations.coco.json`:

```
9b3dce76d0cb0a4c7efdecae0b82b0129de5e50b869df2e36519e122d0519947
```

Check it in a Colab cell (`!` prefix) or any shell:

```bash
sha256sum "$DATA_ROOT/labels/golden_A/ground_truth/test/_annotations.coco.json"
```

`perception.labeling.golden_truth.build` prints the same checksum when it rebuilds the file.

**Scoring a model on golden A** with `evaluation/team1/detection_map.py`. Results go outside
`golden_A`; add `checkpoint=...` to score a fine-tuned model next to the ready-made one:

```python
from evaluation.team1.detection_map import compare

gt = f"{DATA_ROOT}/labels/golden_A/ground_truth"  # reads gt/test/_annotations.coco.json
compare("medium", gt, split="test", out=f"{DATA_ROOT}/results/golden_A_medium.json")
```
