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

**Golden set B** (`$DATA_ROOT/labels/golden_B/`, tracking; how it was made:
[golden tracking guide](../docs/labeling/golden_tracking_guide.md)):

```
labels/golden_B/
├── ground_truth/             # the answer key for TrackEval (MOTChallenge format), made by
│   │                         # perception.labeling.golden_tracking_truth.build from cvat/
│   ├── seqmaps/              # GoldenB_person-test.txt, GoldenB_bag-test.txt
│   ├── GoldenB_person-test/<window_id>/   # gt/gt.txt, seqinfo.ini, img1/000001.jpg ... 000050.jpg
│   └── GoldenB_bag-test/<window_id>/      # the same for bags (backpack, handbag, suitcase as one class)
├── cvat/<window_id>.xml      # the original labels: CVAT for video 1.1 exports, one per window; never edit
├── frames/<window_id>/       # ┐ SAM 3 drafts and run records
├── <window_id>/              # │ images.zip + drafts_cvat.xml (one CVAT task per window)
├── trial/                    # │ the 10-frame trial
├── manifest.csv, run.json, settings.json  # ┘
└── Golden_B_timing_log.xlsx  # labeling times
```

`<window_id>` is `<n>_<clip>`, n = the row in
[`splits/golden_tracking_windows.csv`](splits/golden_tracking_windows.csv). 6 windows (3 school,
2 bus, 1 hospital) of 10 s at 5 fps = 50 frames each, 300 frames in total; 1 ignore region
(window 3). Same rules as golden A: frozen test data, never train on it or pick models with it, don't
edit files inside `golden_B`.

**Frozen version.** SHA-256 of every text file in `golden_B/ground_truth/` (the build prints them):
added after the first build.

**Scoring a tracker on golden B** with TrackEval (`mot_challenge_2d_box`): see the guide's §5 and
`golden_tracking_truth.py` for the conventions (frames 1–50, 0-based pixel boxes in the 1280-px
frames, ignore boxes as flag 0 + class 8, and `drop_ignored()` on the tracker's rows before TrackEval).

## Annotation process (golden A and B)

What a datasheet asks about how the labels were made (Gebru et al., §3.3 "Collection Process" and
§3.4 "Preprocessing/cleaning/labeling"):

- **Who:** one labeler, Nour (P2, a team member). There was no second labeler,
  so there is no inter-annotator agreement measure; treat the labels as one careful person's
  judgement.
- **Tool and dates:** CVAT online (app.cvat.ai). Golden A on 2026-12-05; golden B on 2026-12-06.
- **How:** the labeler corrected SAM 3 draft boxes (golden A's frozen 4-class settings), plus
  ByteTrack draft IDs for B, rather than labeling from nothing. Exception: golden A's frames 1–10
  were labeled from scratch, as a timing baseline and anchoring check
  ([detection guide](../docs/labeling/golden_detection_guide.md) §5–§6).
- **Time:** golden A: `golden_A/Golden_A_timing_log.xlsx`; golden B: 83 min for 300 frames,
  `golden_B/Golden_B_timing_log.xlsx` (both on Drive).
- **Rules:** each guide tags every rule with its source; where we depart from a benchmark it is
  marked **[Project]** with the reason ([detection guide](../docs/labeling/golden_detection_guide.md),
  [tracking guide](../docs/labeling/golden_tracking_guide.md) §2).
- **Raw labels kept:** the CVAT exports (`golden_A/cvat/`, `golden_B/cvat/`) are kept unchanged; the
  ground truth is rebuilt from them by code (`golden_truth.py`, `golden_tracking_truth.py`).

Gebru, T., Morgenstern, J., Vecchione, B., Wortman Vaughan, J., Wallach, H., Daumé III, H., &
Crawford, K. (2021). Datasheets for Datasets. *Communications of the ACM* 64(12):86–92.
https://doi.org/10.1145/3458723
