# AGENTS.md — shared project context and rules

Read this whole file before you change anything. It is short on purpose: details live in the files it
links to. Claude Code loads it through `CLAUDE.md`; Codex, Cursor and others read it directly.

## 1. The project in five lines

- Face-blind video analytics proof of concept for **Airbus**, AUB Advanced ML, Fall 2026.
- Input: a recorded video clip. Output: heads-blurred annotated video, an **ownership timeline**
  (who owns which object, and its state), and an **event list** (unattended/abandoned object, handoff,
  taken by non-owner, object left in zone, restricted-zone entry, loitering).
- **No facial recognition, ever.** Heads are blurred before any downstream model sees a frame.
- Course deadline **Wed Dec 16, 2026**; Airbus demo late December on footage the system has never seen.
- Full scope: [docs/project-scope.md](docs/project-scope.md). Why the teams are split this way:
  [docs/team-split-plan.md](docs/team-split-plan.md).

## 2. Two teams, one pipeline

| | Team 1 — Video AI & System Integration | Team 2 — Behavioral AI & Pattern Recognition |
|---|---|---|
| Members (GitHub) | `@Ahmad-Zeid` `@wardhashish` `@nour-sakr` `@rozanwehbe` | `@HananZ29` `@Tia-Charaf` `@mms161` |
| Owns | `perception/` `serving/` `evaluation/team1/` | `behavior/` `evaluation/team2/` |
| Produces | `tracks.jsonl` | `ownership.jsonl`, `events.jsonl` |
| Deep learning | RF-DETR distilled from SAM 3 + active learning; face-free re-ID (OSNet / DINOv2) in the tracker | Appearance-free action recognition (keypoint / MViTv2-S / Qwen3-VL / fusion); learned owner linking (rules / GRU / pair transformer) |

Joint (both teams review): `contracts/`, `configs/`, `evaluation/common/`, `evaluation/e2e/`, root files.

```
video ─► perception/ (detect → pose → blur heads → track + re-ID) ─► tracks.jsonl
      ─► behavior/   (ownership, actions, event engine + configs/indicators.yaml) ─► ownership.jsonl, events.jsonl
      ─► serving/    (API on AWS, dashboard, end-to-end runner)
```

Each team's folder has its own `AGENTS.md` with team-specific context. Read it when you work there.

## 3. Repo map

| Path | What | Owner |
|---|---|---|
| `contracts/` | Pydantic schemas + validator + sample fixtures for the three JSONL files | Joint |
| `configs/` | `indicators.yaml` (all event thresholds), `zones/<camera>.yaml`, model configs | Joint |
| `perception/` | `labeling/` `detector/` `tracking/` `privacy/` `reid/` | Team 1 |
| `serving/` | `api/` `dashboard/` `pipeline/` (end-to-end runner) | Team 1 |
| `behavior/` | `ownership/` `actions/` `events/` | Team 2 |
| `evaluation/` | `common/` (matching utils), `team1/`, `team2/`, `e2e/` | per folder |
| `notebooks/` | Thin Colab/Kaggle drivers, one folder per team | per folder |
| `data/` | Download/selection **scripts only**. Never data | Joint |
| `docs/decisions/` | Decision log (one file per decision) | Joint |
| `tests/` | pytest, CPU-only, no downloads | per test |

## 4. Hard rules (CI, reviewers and agents all enforce these)

1. **Privacy.** No face detection *features*, face embeddings, emotion, "nervousness", demographic or
   appearance-based indicators. Face/head *location* is allowed only to blur it. Track IDs are scoped to
   one video and never linked across videos or days.
2. **No data in git.** No videos, frames, crops, datasets, model weights, or pipeline outputs. The repo is
   Staged footage shows real faces of consenting classmates: it lives only in the shared
   private Drive, never in git, issues, PRs, or W&B media.
3. **Licenses.** Do not use or `pip install` **Ultralytics YOLO** (AGPL), **VideoMAE weights**
   (CC BY-NC), **RF-DETR XL/2XL** (PML), or Market-1501 / MSMT17 / DukeMTMC data. Allowed: RF-DETR N–L,
   SAM 3 / 3.1, supervision/ByteTrack, rtmlib/RTMPose, YuNet, torchreid/OSNet, DINOv2, MViTv2-S
   (torchvision), Qwen3-VL. Anything new: check the license and note it in the PR.
4. **Stay in your lane.** Only change files your team owns unless the task says otherwise. Never edit
   `contracts/` unless a human explicitly asked for a contract change (process: `contracts/README.md`).
   Read other teams' code; don't refactor it.
5. **Contracts are the interface.** Never import from the other team's package. Team 2 reads
   `tracks.jsonl`, not `perception.*` objects. Both sides import only `contracts`.
6. **Configs, not constants.** Thresholds, zones, class lists, paths and hyperparameters go in YAML under
   `configs/` (or the experiment config), not in code.
7. **Reproducible runs.** Every training/eval run logs: git commit, config, dataset version, seed, metrics.
   Use W&B (`wandb`, project `faceblind-va`). Results without a commit hash don't go in the report.
8. **Logic in modules, not notebooks.** Notebooks only install the repo, set paths, and call functions.

## 5. How work flows

- `main` should always work. Changes reach it through PRs from short-lived branches with a clear
  name (e.g. `ahmad/head-blur`).
- Usual flow: branch → PR → CI green → a teammate reviews (CODEOWNERS suggests who) → merge
  (squash by default). Review and CI are expected but not enforced by GitHub.
  Link the issue if there is one. For joint folders, get a look from each team.
- PRs stay small (aim < 400 changed lines, excluding generated files). One concern per PR.
- Full detail, Colab workflow and experiment conventions: [CONTRIBUTING.md](CONTRIBUTING.md).

## 6. Commands

```bash
make setup                         # uv sync + pre-commit hooks (once)
uv sync --extra perception         # or --extra behavior / --extra serving / --extra tracking
make check                         # ruff + pytest — run before every PR (CI runs the same)
make format                        # auto-fix lint and formatting
uv run python -m contracts.validate tracks path/to/tracks.jsonl
```

## 7. Decisions and status — where things live

- **Decisions** → `docs/decisions/NNNN-short-title.md`, one file each, never edited after acceptance
  (write a new one that supersedes it). The index is [docs/decisions/README.md](docs/decisions/README.md).
  When a decision changes a rule above, update this file in the same PR.
- **Tasks and status** → GitHub Issues + milestones, not this file.
- **Experiment results** → W&B. Summaries for the report → `docs/results/` (create when needed).
- **Personal notes / local paths / your preferences** → `CLAUDE.local.md` or `AGENTS.local.md`
  (gitignored). Never put personal setup in this file.

## 8. Instructions for coding agents

- Before coding: read this file, the team `AGENTS.md` for the folder you're in, and any decision record
  the task touches. If the task conflicts with a rule here, stop and ask the human.
- Make the smallest change that does the task. Don't add dependencies, rename folders, or reformat
  unrelated code without being asked. New dependency → add it to the right extra in `pyproject.toml`.
- Write or update tests for anything in `contracts/`, `evaluation/`, event rules, and data transforms.
  Tests must run on CPU in seconds with no downloads (use `contracts/fixtures/` or tiny synthetic data).
- Run `make check` before saying you're done. Report honestly if anything fails.
- Never commit secrets, data, weights, or notebook outputs. Never push to `main` directly.
- Commit messages: imperative, prefixed with scope — `perception: add YuNet head blur`,
  `behavior: GRU ownership baseline`, `contracts: add optional track.velocity`.
- If you learn something the whole team needs (a gotcha, a broken model version, a GPU memory number),
  propose a one-line addition to the relevant `AGENTS.md` in your PR — don't silently keep it local.
