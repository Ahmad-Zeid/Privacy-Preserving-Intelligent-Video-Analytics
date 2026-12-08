# Team 2 notebooks

| Notebook | Owner | What |
|---|---|---|
| `hz-meva-exploration.ipynb` | @HananZ29 | P1.0: MEVA action data exploration (classes, durations, window coverage, person size, integrity, blurred examples); logic in `behavior/actions/data_stats.py` |
| `hz-pose-pilot.ipynb` | @HananZ29 | P1.1 pilot: RTMPose extraction on a seeded train/val subset, pose quality, model-input walk-through, optional sanity training (tagged `pilot`) |
| `hz-pose-extraction.ipynb` | @HananZ29 | P1.1 full train + val RTMPose extraction (resumable, CPU runtime); run through the driver (`SEQUENCE="extract"`) |
| `hz-stgcn-train.ipynb` | @HananZ29 | P1 keypoint model: checks the extracted poses, pose coverage, count-only shortcut baseline, ST-GCN dev run (val only), confusion and person-size tables, skeleton plots of confident mistakes |
| `hz-window-study.ipynb` | @HananZ29 | Window-length study on val: identical ST-GCNs at 8/16/32 points, count-equalised probe and controls (`behavior/actions/window_study.py`); driver sequence `compare` |
| `hz-data-v2.ipynb` | @HananZ29 | P1 audit recovery: split v2 (person actor), manifest v2, selective pose migration + extraction, real-data gate G1-G6 and v1/v2 shortcut baselines (`behavior/actions/{split_v2,pose_migrate,data_gate}.py`); driver sequence `data-v2`; no training |
| `hz-p1-driver.ipynb` | @HananZ29 | Unattended run of a sequence from `configs/actions/p1_driver.yaml` (`validate`: exploration then pose pilot; `extract`: full extraction; `compare`: window study), each unchanged in a fresh kernel; stops at the first failed validation; executed copies + `status.json` on Drive (`results/p1-driver/`) |
| `hz-p1-kaggle.ipynb` | @HananZ29 | The same sequences on Kaggle (Colab unavailable): Drive is mirrored with rclone, outputs pushed to Drive every 5 min (`behavior/actions/drive_mirror.py`, `configs/actions/kaggle.yaml`); plus `smoke` and the interactive `visual` sign-off. Setup and run order: [KAGGLE.md](KAGGLE.md) |
