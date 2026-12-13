# P1 on Kaggle (Colab unavailable from 2026-12-08)

Driver: `hz-p1-kaggle.ipynb`. Logic: `behavior/actions/drive_mirror.py`. Config:
`configs/actions/kaggle.yaml`. The P1 notebooks, configs, gates, fingerprints, run locks and resume
logic are the same as on Colab; `hz-p1-driver.ipynb` still works when Colab is back.

**How data moves.** Kaggle cannot mount Drive. `DATA_ROOT` on Kaggle is `/tmp/p1/data`, a local
mirror of the Drive folder `faceblind-va/data` kept with rclone:
- before a sequence: pull only what it reads (`pull` lists in `kaggle.yaml`);
- while it runs: push its outputs to Drive every 2 minutes, each path in its own thread (status and
  gate files never wait behind poses), and once more at the end, also after a failure. A killed
  session loses at most 2 minutes; rerunning the same sequence resumes from Drive;
- pose folders and the annotations (`packed` in `kaggle.yaml`) travel as tar shards under
  `packs/<folder>/` on Drive, each with a sha256 per file that is checked before a file is placed.
  Drive accepts only a few new files per second: 22k single pose files took ~4 h to upload (run
  20261210-000359, killed before any extracted pose reached Drive); a 2,000-file shard takes
  seconds. New poses are packed newest first, so extracted poses go up before reusable copies.
  `poses/rtmpose-m-v1` and `meva-data-repo` have no packs until the first data-v2 run pulls them
  file by file (~40 min) and pushes their packs; later runs pull the packs in about a minute. The
  single files of `poses/rtmpose-m-v2` on Drive (that killed run's partial upload) are not used;
- Drive allows two folders with the same name, and rclone then resolves a path to either one.
  On 2026-12-10, two sync threads each created `packs`. Every session now:
  - first merges same-named `packs` folders by id. Files are moved, not copied, and every file
    must end up in the kept folder with its md5. Nothing is deleted; the emptied copy is renamed
    `packs-duplicate-<time>`.
  - creates the folders it writes to one after another, before the sync threads start.
  - refuses any path that still exists twice.
  Every sequence reads pose and annotation archives only: a missing archive stops the run instead of
  falling back to 27k single files;
- `rclone copy` only: nothing on Drive is deleted, and read-only folders (`meva-data-repo`,
  `poses/rtmpose-m-v1`, superseded results and runs) are never written.

Videos are not on Drive (they never were): extraction streams each needed MEVA video from MEVA's
public S3 bucket and deletes it after use, as on Colab. Only windows whose inputs changed are
re-extracted (`pose_migrate.py`); the rest are reused from `poses/rtmpose-m-v1`.

## One-time setup (~15 min)

On your PC:
1. Install rclone: `winget install Rclone.Rclone`, then open a new terminal.
2. Run `rclone authorize drive` and sign in with the Google account that sees
   `faceblind-va/data`. Copy the JSON printed between `--->` and `<---` (one line starting
   `{"access_token":`). This is the Drive token.
3. Drive folder id: open `faceblind-va/data` in Drive; the id is the last part of the URL.
4. GitHub: a classic token with `repo` scope (as for Colab). Or, without a token: make a bundle
   (`git bundle create outputs/faceblind.bundle HEAD`) and upload it as a **private** Kaggle dataset;
   the driver clones it when it is attached.

On Kaggle:
1. Account settings: verify your phone number (needed for Internet and GPU).
2. Create > New Notebook > File > Import Notebook: upload `notebooks/team2/hz-p1-kaggle.ipynb`. It
   stays private; never share it or make it public.
3. Notebook sidebar > Session options: **Internet on**.
4. Add-ons > Secrets: add `RCLONE_DRIVE_TOKEN` (step 2), `DRIVE_DATA_FOLDER_ID` (step 3),
   `GH_TOKEN`, and tick **attach** for each one in this notebook.

## Runs, in order

| `SEQUENCE` (cell 1) | Accelerator | How | Time | GPU hours |
|---|---|---|---|---|
| `smoke` | None | Run all | ~5 min | 0 |
| `data-v2` | None | Save Version > Save & Run All (Commit) | ~3-5 h | 0 |
| `visual` | None | Run all, interactive (below) | ~15 min | 0 |
| `thinning-checks` | GPU T4 | Save & Run All | ~45 min | ~0.75 |
| `thinning` | GPU T4 | Save & Run All | ~5 h | ~5 |

1. **smoke** checks, in about 5 minutes, without training: Drive layout, annotation pin, a write
   to Drive read back by hash, sizes of what data-v2 pulls, MEVA video reachability, imports,
   one RTMPose inference, git state, the CPU tests (including real rclone), disk, RAM and GPU.
   Expect `smoke test passed`. Do not launch data-v2 otherwise.
2. **data-v2**: progress is on Drive while it runs:
   `results/p1-driver/<time>-data-v2-kaggle/status.json` and the executed notebook (every 2 min),
   `results/data-v2/<run>/gate.json`, and new shards in `packs/poses/rtmpose-m-v2/`. Before any
   download, the driver runs a two-cell notebook through nbclient (seconds), and refuses a stale
   checkout (`STALE CODE`). Most of the time is the one-time v1 pull and pose extraction.
3. **visual**: interactive only (the driver refuses Save & Run All). Run all: cell 4 shows the
   blurred crops and cell 5 stops on purpose. Look at every crop, set `VISUAL_OK = True` (or
   `False`) in cell 5 and run it; it signs `gate.json` and pushes it. Then **Edit > Clear All
   Outputs** and do not save a version with outputs.
4. Send the shortcut table (`gate.json` > `shortcuts`) before the GPU steps (audit §5).
5. **thinning-checks**, then **thinning**: refuse to run without an approved gate. Screening
   seeds 0-1 (exploratory), seed 2 for contenders (final); results in `runs/study-v2/` on Drive.

After a failure or the 12 h limit: rerun the same sequence. Finished work is reused (poses, runs,
checkpoints); `status.json` and the executed notebook on Drive show the failing cell.

## Limits the driver checks

| | Kaggle (Dec 2026; check the session panel) | Checked by |
|---|---|---|
| Session | 12 h per session, also Save & Run All | rerun resumes |
| GPU quota | 30 h per week (yours) | data-v2 and visual need none; ~6 h in total |
| Disk | `/tmp/p1` on the container disk; `/kaggle/working` (20 GB, saved) is not used | `min_free_gb` per sequence |
| RAM | about 30 GB | `min_ram_gb: 12` |

Never run two sessions on the same sequence at once. Run locks also guard each folder on Drive. A
lock left by a killed session is taken over after 10 minutes.

## Privacy and credentials

- Secrets live only in Kaggle Secrets. They are never printed, and never written to
  `/kaggle/working` or Drive. The rclone config is `/tmp/p1/rclone.conf` with mode 600, and goes
  away with the session. The GitHub token is not kept in the clone.
- The Drive token can read and write your whole Drive. Revoke it after the project: Google
  account > Security > Third-party access > rclone. Optional: your own Google OAuth client
  (`RCLONE_DRIVE_CLIENT_ID`, `RCLONE_DRIVE_CLIENT_SECRET`, authorize with
  `rclone authorize drive <id> <secret>`). It uploads faster than rclone's shared client.
- Person crops appear only in the interactive visual session; `person-images` outputs are stripped
  from every executed notebook, as on Colab.

## P1's data in your own Drive

`faceblind-va/data` belongs to Nour. Every file P1 wrote there is yours: no file of another
contributor is inside `meva-data-repo`, `manifests`, `poses`, `packs`, `results`, `runs` or
`wandb` (checked 2026-12-10); `labels` is Nour's. P2 may read `manifests` and `meva-data-repo`,
so those originals stay where they are.
1. `My Drive/faceblind-va-p1/data` holds what the sequences read, under the same paths. Copies
   count against your storage quota, so check it first (drive.google.com/settings/storage); a
   full quota also blocks every upload of a Kaggle run.
2. Kaggle > Add-ons > Secrets: set `DRIVE_DATA_FOLDER_ID` to the id of that `data` folder. Paths
   inside stay the same, so no code or config changes.
3. Remove the originals in Nour's folder only after the next run read the copies (every pose file
   is sha256-checked when its archive is unpacked) and you confirmed it.
