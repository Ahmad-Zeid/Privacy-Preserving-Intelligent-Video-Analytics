# P1 pipeline execution guide: from raw video to every reported number (2026-12-14)

Owner: @HananZ29 (Team 2, P1). How to run the whole chain behind P1's results, stage by stage, and
what was checked to show that the reported numbers really come from it (§6). Results themselves are
in [p1-final-results.md](p1-final-results.md); commands there (§11) are the same as here.

Data, videos, weights and run folders are never in git (AGENTS.md rule 2). They live on the shared
Drive (`faceblind-va-p1/data/…`, mirrored with rclone or the Kaggle Secrets `RCLONE_DRIVE_TOKEN` and
`DRIVE_DATA_FOLDER_ID`). Paths below use `$DATA_ROOT` for a local copy of that folder.

## 0. Setup

```bash
uv sync --extra behavior                 # Team 2 stage, ST-GCN, MViTv2-S adapter, evaluation (CPU is enough)
uv sync --extra perception               # Team 1 stage: RF-DETR, RTMPose, ByteTrack, DINOv2 (GPU recommended)
uv run python -m contracts.validate tracks path/to/tracks.jsonl   # check any stage output
```

Weights (Drive only, verified by sha256 before use):

| Model | File | Owner | sha256 (prefix) |
|---|---|---|---|
| Detector RF-DETR-M | `rfdetr-m-pipeline-final-v1-s0/checkpoint_best_total.pth` | Team 1 | `5c7b1b2d` |
| Re-ID DINOv2 ViT-S/14 (MEVID, blurred) | `dinov2-vits14-mevid-blur-s0/model.pth` | Team 1 | `accab199` |
| Keypoint ST-GCN W32, seeds 0–2 | `runs/study-v2/rtmpose-m-v2/W32-s{0,1,2}/best.pt` | P1 | per run in `study_v2.json` |
| RGB MViTv2-S (heads blurred) | `runs/p2-rgb-actions-mariam/best.pt` | P2 | md5 unchanged since val (epoch 7) |
| Ownership pair transformer | `ownership_models/transformer-s0/model.pt` | P3 | `cc3e8fd1` |

Frozen settings: `configs/perception.yaml` (Team 1), `configs/actions/stgcn_pose.yaml`,
`configs/actions/p1_final.yaml` (seeds, frozen fusion weight 0.5, `a01e56c`),
`configs/ownership/pipeline.yaml` (transformer, `min_prob` 0.3, hold 0.5 s), `configs/indicators.yaml`.

## 1. Stage map

| # | Stage | Command | Input → output | Who ran it for the reported results |
|---|---|---|---|---|
| 1 | Detect, pose, **blur heads**, track | `python -m perception.run VIDEO --out tracks.jsonl` | raw video → `tracks.jsonl` (boxes, RTMPose keypoints, `head_bbox`) | Team 1 (Ahmad), commit `133f92b`, 10 fps |
| 2 | RGB per-person scores (optional) | `python -m behavior.actions.rgb_runtime TRACKS --video V --checkpoint P2/best.pt --out rgb_scores.jsonl` | raw video + tracks → `rgb_scores.jsonl` (heads blurred inside each crop) | P1, Kaggle `golden` (`6f84b00`, GPU) |
| 3 | Actions, ownership, events | `python -m behavior.run TRACKS --out-dir OUT --actions-model W32-s0/best.pt [--rgb-scores rgb_scores.jsonl] [--ownership-model rules]` | tracks (+ RGB scores) → `ownership.jsonl`, `events.jsonl` | P1, inside `golden_eval` (`08ab1cf`, `6124df8`) |
| 4 | Event scoring | `python -m evaluation.team2.golden_eval …` | events + golden labels → `golden_eval.json` | P1, once per configuration |
| 5 | Demo videos | `P1-Deliverables/scripts/render_golden_demo.py` | raw video + stages 1–4 → annotated MP4 (heads blurred first) | P1, 2026-12-14 |

Stage 1 and 3 in one command (Team 1's runner; needs both extras and Team 1's weights; it does not
take RGB scores):

```bash
uv run --extra perception --extra behavior python -m serving.pipeline.run VIDEO.avi \
    --out-dir outputs/clip --actions-model $DATA_ROOT/runs/study-v2/rtmpose-m-v2/W32-s0/best.pt
# writes tracks.jsonl, ownership.jsonl, events.jsonl, blurred.mp4, annotated.mp4, run.json
```

## 2. Raw video → tracks (Team 1)

```bash
export FACEBLIND_DETECTOR_WEIGHTS=$DATA_ROOT/models/rfdetr-m-pipeline-final-v1-s0/checkpoint_best_total.pth
export FACEBLIND_REID_WEIGHTS=$DATA_ROOT/models/dinov2-vits14-mevid-blur-s0/model.pth
uv run --extra perception python -m perception.run VIDEO.avi --out OUT/<clip>/tracks.jsonl
uv run python -m contracts.validate tracks OUT/<clip>/tracks.jsonl
```

Order inside the stage is fixed: decode at 10 fps → detect → pose → blur heads → track → stitch →
drop ghost tracks. For the golden clips Team 1 delivered the output with its `run.json` (commit,
config sha256, both weight sha256). P1 did not rerun this stage; it verified the delivery (§6, row 1):

```bash
uv run python -c "import json, pathlib; from evaluation.team2.golden_tracks import verify_delivered; \
d = pathlib.Path('$DATA_ROOT/tracks/team1-golden'); \
print(json.dumps(verify_delivered(d, sorted(p.name for p in d.iterdir() if p.is_dir())), indent=1))"
```

To regenerate the golden tracks from the raw videos (needs Team 1's two weight files; refuses any
other weights, config or commit), P1's wrapper runs Team 1's frozen code in its own checkout:

```bash
git worktree add ../team1-133f92b 133f92b && (cd ../team1-133f92b && uv sync --extra perception)
uv run python -m evaluation.team2.golden_tracks --clips team2_golden_events.jsonl.clips.txt \
    --team1-checkout ../team1-133f92b --python ../team1-133f92b/.venv/bin/python \
    --detector-weights checkpoint_best_total.pth --reid-weights model.pth \
    --videos $DATA_ROOT/videos --out golden_tracks/team1-133f92b
```

## 3. Tracks → actions, ownership, events (Team 2)

```bash
W=$DATA_ROOT/runs/study-v2/rtmpose-m-v2/W32-s0/best.pt
# rules ownership
uv run --extra behavior python -W error::UserWarning -m behavior.run <clip>/tracks.jsonl \
    --out-dir OUT/rules/<clip> --ownership-model rules --actions-model $W \
    [--rgb-scores <clip>/rgb_scores.jsonl]
# learned ownership (the pipeline default from configs/ownership/pipeline.yaml)
uv run --extra behavior python -W error::UserWarning -m behavior.run <clip>/tracks.jsonl \
    --out-dir OUT/transformer/<clip> --ownership-model outputs/ownership_models/transformer-s0/model.pt \
    --ownership-threshold 0.3 --ownership-switch-hold 0.5 --actions-model $W \
    [--rgb-scores <clip>/rgb_scores.jsonl]
```

- `-W error::UserWarning` turns any silent fallback (missing checkpoint, missing torch) into an error.
- With `--rgb-scores`, the keypoint and RGB probabilities are fused at the frozen weight 0.5. Action
  scores go into `evidence.model_scores`; events are decided by ownership and object state
  (`behavior/events/engine.py`), so they do not change events.
- Without `--zones`, the three zone indicators cannot fire (no zone files exist for MEVA cameras).

## 4. Held-out event scoring (golden clips)

```bash
uv run --extra behavior python -W error::UserWarning -m evaluation.team2.golden_eval \
    --truth team2_golden_events.jsonl --clips team2_golden_events.jsonl.clips.txt --ann-dir ANN \
    --out outputs/p1-golden-events-d6-rgb --pred-tracks $DATA_ROOT/tracks/team1-golden \
    --actions-model $W --rgb-dir $DATA_ROOT/results/p1-rgb-runtime/golden
uv run --extra behavior python -m evaluation.team2.golden_d6_analysis --d6 outputs/p1-golden-events-d6 \
    --d5 outputs/p1-golden-events --truth team2_golden_events.jsonl \
    --tracks $DATA_ROOT/tracks/team1-golden --out analysis.json --figure p1_golden_d6.png
```

`golden_eval` refuses to overwrite an existing result without `--rerun-reason`, refuses a dirty
checkout, and runs stage 3 itself for both ownership models.

## 5. Action recognition results (MEVA windows, not whole videos)

The action numbers are computed on MEVA's labelled actor windows (manifest v2, `69ff8212…`), not on
the golden videos:

```bash
# poses for every window (Team 1's RTMPose settings); train+val locally or on Kaggle, test only on Kaggle
uv run --extra behavior python -m behavior.actions.pose_extract MANIFEST --data-root $DATA_ROOT --out-dir $DATA_ROOT/poses
# training (done; frozen): 3 seeds of W32
uv run --extra behavior python -m behavior.actions.train --config configs/actions/stgcn_pose.yaml \
    --pose-dir $DATA_ROOT/poses/rtmpose-m --out-dir $DATA_ROOT/runs/W32-s0 --seed 0
# val comparison with P2 and the frozen fusion weight
uv run --extra behavior python -m behavior.actions.val_compare --manifest MANIFEST --study STUDY \
    --p2 mvitv2_s=P2_DIR --out outputs/p1-val-compare --figures
```

Held-out test (once; done 2026-12-14): Kaggle `notebooks/team2/hz-p1-kaggle.ipynb`, `SEQUENCE =
"test-poses-independent"` (CPU) then `"final-eval-independent"` (GPU). The second re-checks the seeds
on val, scores test once, fuses with P2's test probabilities at the frozen weight, and runs
`test_compare` and `subset_compare`. A guard refuses a second scoring. Consolidation, local, reads
only the run's files:

```bash
uv run --extra behavior python -m evaluation.team2.p1_test_report \
    --run outputs/p1-independent/20261214-075550 --val-compare outputs/p1-val-compare/val_compare.json \
    --val-numbers outputs/p1-final/p1_final_numbers.json --out outputs/p1-test-report \
    --figures docs/results/figures
```

## 6. Raw video → results: verification record (2026-12-14)

No model was retrained, no pose re-extracted and nothing tuned for these checks; each one reruns a
frozen step and compares with the file the reported numbers were computed from.

| # | Link in the chain | How it was checked | Result |
|---|---|---|---|
| 1 | Raw video → Team 1 tracks (8 golden clips) | `golden_tracks.verify_delivered` on the delivery: commit, config, weight sha256, sample rate, frame coverage, contract | pass: commit `133f92b` = frozen val run, same config, detector `5c7b1b2d…`, re-ID `accab199…`, 10 fps, coverage ≥ 1.000 on 8/8 clips; tracks contract-valid |
| 2 | Raw video → RGB per-person scores | (a) Kaggle `golden`: parity of the adapter with P2's saved val predictions; (b) P1 recomputed one person's windows on CPU from the raw G299 video and compared with Kaggle's `rgb_scores.jsonl` | (a) 22/22 windows; (b) identical: 47/47 windows, max \|Δp\| 0.0 (below) |
| 3 | Tracks (+ RGB) → ownership and events | public CLI `behavior.run` rerun on G508 and G299 (rules and transformer, W32-s0 + RGB scores), compared byte for byte with the files scored in `outputs/p1-golden-events-d6-rgb/runs/` | identical: 4/4 `ownership.jsonl` and 4/4 `events.jsonl`; all contract-valid |
| 4 | Events → golden P/R/F1 | the scored events are the files of row 3; the scorer is `golden_eval` (tests in `tests/test_golden_eval.py`) | rules 1 TP / 70 FP / 10 FN, transformer 0 / 170 / 11, unchanged with RGB |
| 5 | Poses → test action scores | every macro-F1 in `final.json` recomputed from `W32-s{0,1,2}/test_probs.npz` and P2's `test_probs.npz`, ids and labels checked against manifest v2 | identical to 4 decimals (0.7073 / 0.7113 / 0.6938; RGB 0.8527; fused 0.8736 / 0.8709 / 0.8654) |
| 6 | Val re-check inside the test run | `final_eval` re-scores the selected checkpoints on val before test | max \|Δp\| 0.0 on all three seeds |
| 7 | Demo videos | every frame decoded with ffmpeg; blur checked on frames rendered without overlays | 7 full clips + 8 highlights, 0 decode errors; heads blurred for every detected person |

Row 2 (b): person 11 of G299 (school, 47 windows, 118.5–164.4 s), re-scored on a laptop CPU from the raw
MEVA video (`G299.r13.avi`) and P2's checkpoint with `behavior.actions.rgb_runtime` on a tracks file
holding only that person. Same 47 (track, time) keys as Kaggle's GPU output, every probability equal
to the 6 stored decimals (max |Δp| 0.0), top-1 equal 47/47. Cropping uses only that person's boxes, so
removing the other people does not change the input.

**Not verified locally, and why.**
- Stage 1 itself (raw video → tracks) was not rerun by P1: it needs Team 1's GPU stack and their two
  weight files, and its output was delivered with hashes that match the frozen run. Team 1 owns that
  reproduction.
- `serving.pipeline.run` (Team 1's one-command runner) was not run end to end here for the same reason;
  stages 2–4 were run through their own commands.
- Test poses were not re-extracted (that would be a second pass over test inputs); their count and ids
  were verified against the manifest before scoring (5,463 / 5,463).
