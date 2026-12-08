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
| `v2/train.csv`, `v2/val.csv`, `v2/test.csv` | **Proposed by P1 (2026-12-08), awaiting P2's review.** Split v1 with `actor_id` set to the activity's first `person` actor (v1 kept `actors[0]`, often the object); 2 rows with no person dropped; everything else identical. Rebuild and check: `python -m behavior.actions.split_v2 --ann-dir <KPF dir>` (`docs/results/p1-audit-2026-12-08.md`) |

The detector lists come from Team 2's provisional split (branch `mariam/meva-split`), by date and start hour,
so cameras filming the same moment are always in the same list.
