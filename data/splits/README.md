# Split ID lists

One text/CSV file per split, IDs only. No media.

| File | What |
|---|---|
| `detector_train.txt`, `detector_valid.txt` | MEVA clips for training and checking the detector (324 and 149) |
| `detector_test.txt` | 111 clips nobody trains on, only for final scores. Pick the golden test set from these |
| `golden_clips.txt` | The golden clips, one ID per line (not created yet). Labeling refuses to use them |

The detector lists come from Team 2's provisional split (branch `mariam/meva-split`), by date and start hour,
so cameras filming the same moment are always in the same list.
