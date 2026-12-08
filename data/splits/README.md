# Split ID lists

One text/CSV file per split, IDs only. No media.

| File | What |
|---|---|
| `detector_train.txt`, `detector_valid.txt` | MEVA clips for training and checking the detector (324 and 149) |
| `detector_test.txt` | 111 clips nobody trains on, only for final scores. Pick the golden test set from these |
| `golden_detection_frames.csv` | Golden set (A): 100 detection frames (label_order, clip, site, time, frame), drawn by `perception/labeling/golden_sample.py`. Label them in `label_order` |
| `golden_tracking_windows.csv` | Golden set (B): 6 tracking windows of 10 s at 5 fps |
| `golden_events.csv` | Golden set (C): event clips chosen by hand, scored apart from (A) and (B) |
| `golden_clips.txt` | Every clip in (A), (B) or (C), one ID per line. Written by the same script; labeling refuses to use them |
| `train.csv`, `val.csv`, `test.csv` | MEVA action split **v2** (P2, `data/scripts/make_split.py`, commit df71769): one row per activity window; the actor is the activity's first `person` track. Same windows, spans, labels and split membership as v1 (commit a0efef8), which kept `actors[0]` (often the object). 2 rows whose activity lists no person stay in the CSVs and are skipped by `build_manifest.py`. Checked independently by `python -m behavior.actions.split_v2 --ann-dir <KPF dir>` |

The detector lists come from Team 2's provisional split (branch `mariam/meva-split`), by date and start hour,
so cameras filming the same moment are always in the same list.
