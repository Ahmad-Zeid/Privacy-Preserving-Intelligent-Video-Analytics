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

**Frozen version.** Built on 2026-12-06. SHA-256 of every text file in `golden_B/ground_truth/`, as
`build` prints them (paths relative to `ground_truth/`):

```
0d6708eb13914831ffe49575b0ba435984c3406ada6bf42774b97522435f760e  GoldenB_bag-test/1_2018-03-07.10-55-00.11-00-00.bus.G508/gt/gt.txt
c68f20e7015a3b8aa58b01e2119725d701f6e4f60c54ee435bbfdf4a2a1676eb  GoldenB_bag-test/1_2018-03-07.10-55-00.11-00-00.bus.G508/seqinfo.ini
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  GoldenB_bag-test/2_2018-03-07.16-50-00.16-55-00.bus.G340/gt/gt.txt
f44104f08c1fc71c149ebc5b85dfc2f15a6d109e61006004c2791da5ca676966  GoldenB_bag-test/2_2018-03-07.16-50-00.16-55-00.bus.G340/seqinfo.ini
05a53ebedd0631b0777cc05f04d2be6defb23d636976ddc614c479fb21f05837  GoldenB_bag-test/3_2018-03-07.11-10-00.11-15-00.hospital.G436/gt/gt.txt
05121f17fedae04a7790c3c41e192459781515171b1bf617509adad1bd94a88f  GoldenB_bag-test/3_2018-03-07.11-10-00.11-15-00.hospital.G436/seqinfo.ini
23bf72d4307378a4800c573aa9ab513f92a9978736d1b392f6c12fe811e0194f  GoldenB_bag-test/4_2018-03-13.15-55-00.16-00-00.school.G299/gt/gt.txt
a33131765889967ee69d58f3837b7e94d4df368d25370e6bb301526573b35246  GoldenB_bag-test/4_2018-03-13.15-55-00.16-00-00.school.G299/seqinfo.ini
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  GoldenB_bag-test/5_2018-03-07.10-55-01.11-00-01.school.G419/gt/gt.txt
96809c220ca54fb511c2d6876f5e1e9912b3a36ca1738c4007a29189d8a4a6fd  GoldenB_bag-test/5_2018-03-07.10-55-01.11-00-01.school.G419/seqinfo.ini
25b9c0c40f26d2750e93785e8fa8a59b8122752ae71eba5ea1cfc583fed9d606  GoldenB_bag-test/6_2018-03-13.15-55-00.16-00-00.school.G638/gt/gt.txt
bb032d2e343043880420530fdb3bfc8d3c29637618082f85eabbd1f684aa7b47  GoldenB_bag-test/6_2018-03-13.15-55-00.16-00-00.school.G638/seqinfo.ini
4d9de2c906e595b9618234f1243b7af00258c8e9330f34a6f6ce42f616e692c0  GoldenB_person-test/1_2018-03-07.10-55-00.11-00-00.bus.G508/gt/gt.txt
c68f20e7015a3b8aa58b01e2119725d701f6e4f60c54ee435bbfdf4a2a1676eb  GoldenB_person-test/1_2018-03-07.10-55-00.11-00-00.bus.G508/seqinfo.ini
3b5e326d4e3c23faf9b1a27d4bdaa811b5f22208c731370ec57a8fb2f897aeb6  GoldenB_person-test/2_2018-03-07.16-50-00.16-55-00.bus.G340/gt/gt.txt
f44104f08c1fc71c149ebc5b85dfc2f15a6d109e61006004c2791da5ca676966  GoldenB_person-test/2_2018-03-07.16-50-00.16-55-00.bus.G340/seqinfo.ini
c01a8cd7a2226c53a84f76fbf2775388c44aa6b20c0c835979723a39869e7500  GoldenB_person-test/3_2018-03-07.11-10-00.11-15-00.hospital.G436/gt/gt.txt
05121f17fedae04a7790c3c41e192459781515171b1bf617509adad1bd94a88f  GoldenB_person-test/3_2018-03-07.11-10-00.11-15-00.hospital.G436/seqinfo.ini
84e2a8f1c612c0f85f3445b4d6ee8db14913a8e69884f253d7128334566edc24  GoldenB_person-test/4_2018-03-13.15-55-00.16-00-00.school.G299/gt/gt.txt
a33131765889967ee69d58f3837b7e94d4df368d25370e6bb301526573b35246  GoldenB_person-test/4_2018-03-13.15-55-00.16-00-00.school.G299/seqinfo.ini
579f24a684b63884329f9f7fd24651983eaf754c6003797eb3f41e31db5408cd  GoldenB_person-test/5_2018-03-07.10-55-01.11-00-01.school.G419/gt/gt.txt
96809c220ca54fb511c2d6876f5e1e9912b3a36ca1738c4007a29189d8a4a6fd  GoldenB_person-test/5_2018-03-07.10-55-01.11-00-01.school.G419/seqinfo.ini
57f9189fb9a0a5730947c6838f644e7907f0ff8599d8a883e21418a9c41b5c6f  GoldenB_person-test/6_2018-03-13.15-55-00.16-00-00.school.G638/gt/gt.txt
bb032d2e343043880420530fdb3bfc8d3c29637618082f85eabbd1f684aa7b47  GoldenB_person-test/6_2018-03-13.15-55-00.16-00-00.school.G638/seqinfo.ini
114e3a0e7f8825199788fdc98db5c6ca8367d58986d1322870d633a5672a7b52  seqmaps/GoldenB_bag-test.txt
114e3a0e7f8825199788fdc98db5c6ca8367d58986d1322870d633a5672a7b52  seqmaps/GoldenB_person-test.txt
17cb4ae84039835e8290dd2f63aaa81fc6a8c15b111aa56057e4f87f92615243  (all 300 frames in img1/, in window order)
```

Windows 2 and 5 have no bags: their bag `gt.txt` is empty (`e3b0c442…` is the SHA-256 of an empty
file), so bag scores come from windows 1, 3, 4 and 6, and a tracker's bag boxes in windows 2 and 5
all count as false positives. Each `seqinfo.ini` is the same in both sets, as are the two seqmaps.

Counts (tracks / boxes; bags = backpack + handbag + suitcase; ignore boxes are in both sets):

| Window | People | Bags | Ignore |
|---|---|---|---|
| 1 bus G508 | 1 / 50 | 1 / 50 | 0 / 0 |
| 2 bus G340 | 2 / 79 | 0 / 0 | 0 / 0 |
| 3 hospital G436 | 15 / 650 | 6 / 217 | 1 / 50 |
| 4 school G299 | 3 / 150 | 10 / 451 | 0 / 0 |
| 5 school G419 | 1 / 48 | 0 / 0 | 0 / 0 |
| 6 school G638 | 3 / 63 | 1 / 43 | 0 / 0 |
| **Total** | **25 / 1040** | **18 / 761** | **1 / 50** |

Check them in Colab (`!` prefix) or any shell, from `golden_B/ground_truth/`:

```bash
cd "$DATA_ROOT/labels/golden_B/ground_truth" && find . -name '*.txt' -o -name '*.ini' | sort | xargs sha256sum
```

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
