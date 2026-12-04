# How we work

Seven people, two teams, five weeks. The process below exists to keep `main` working and stop the
two teams from stepping on each other.

> **This is our starting point, not a fixed law.** If something slows us down, propose a change in a
> PR and we'll update this file. Rules everyone must
follow are in [AGENTS.md](AGENTS.md); this file is the how-to.

## 1. Branches: three steps

1. **Start a task:** create a branch off `main` with any clear name, e.g. `ahmad/head-blur`.
2. **Finish it:** open a PR. Ideally wait for the automatic checks to pass and a teammate to look at it.
3. **Merge.** The branch is deleted automatically.

GitHub only enforces two things on `main`: changes come in through a PR, and history can't be
force-pushed or deleted. Review and passing checks are team habits, not hard blocks. Skip them when it
makes sense (a typo, an urgent fix), but by default ask for a review, especially on shared folders.

That's all most people need. A few habits that help:

- Keep branches short (a few days). Pull the latest `main` into your branch every day or so.
- Work that isn't finished but doesn't break anything can be merged switched off in config
  (`enabled: false`), instead of keeping a branch open for a week.
- **Releases:** at each milestone the integration lead creates a GitHub release (a named bookmark on a
  commit, e.g. `v1-e2e`, `airbus-demo`). The AWS deployment uses a release, so we always know exactly
  which version is running. Nobody else needs to touch these.

**Why only `main` and no `dev` branch?** A `dev` branch exists to stop untested work from reaching the
stable branch. Here the automatic checks and review on every PR already do that, so `dev` would only add
a second merge and let two branches drift apart. It also keeps one answer to "which code produced this
model?": a commit on `main`. Most professional teams work this way (trunk-based development). If Airbus
later runs a live system next to a staging one, we add a `dev` → staging branch then.

## 2. Issues, PRs, reviews

1. **Issue first.** Every task is a GitHub issue with a team label (`team-1`, `team-2`, `joint`), a
   type label (`experiment`, `feature`, `bug`, `data`, `docs`), an assignee, and a milestone. Use the
   templates. Experiments use the **Experiment** template (hypothesis, config, metric, compute).
2. **Branch** from up-to-date `main`. Link the issue in the PR (`Closes #12`).
3. **PR** using the template. Keep it small: one concern, aim for < 400 changed lines.
4. **CI** (`make check`: ruff + pytest) should be green. A red check means something's broken; fix it
   before or right after merging.
5. **Review.** CODEOWNERS requests the right team automatically. Reviewer checks the PR checklist,
   especially: no data/weights, no forbidden licenses, contracts untouched (or properly reviewed),
   thresholds in config.
6. **Merge.** Both options are allowed:
   - **Squash and merge** (default choice): the whole PR becomes one commit on `main`. History stays
     one-line-per-change, the "wip" and "fix typo" commits disappear, and undoing a PR is one revert.
   - **Create a merge commit**: keeps every commit from your branch. Use it when the individual commits
     are meaningful and you want to keep them.

**Joint folders** (`contracts/`, `configs/`, `evaluation/common|e2e/`, root files): get a look from
someone on **each** team before merging, since changes there affect both teams.

**Before requesting review**, read your whole diff yourself. Reviewers: be suspicious of new dependencies, huge diffs, copy-pasted
boilerplate, tests that test nothing, and silently changed thresholds.

## 3. Training on Colab / Kaggle / HPC

The rule: **code lives in the repo, the notebook is a thin driver.** A notebook should be ~6 cells.

```python
# 1. Secrets from the Colab Secrets panel (key icon), never pasted into cells
from google.colab import userdata; import os
GH_TOKEN = userdata.get("GH_TOKEN")              # read-only token for this private repo
os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")

# 2. Get the code at a known branch
BRANCH = "ahmad/rfdetr-pseudolabel"
!git clone -q -b $BRANCH https://$GH_TOKEN@github.com/Ahmad-Zeid/Privacy-Preserving-Intelligent-Video-Analytics.git repo
%cd repo
!pip install -q -e ".[perception,tracking]"     # keeps Colab's own torch

# 3. Data from the shared Drive
from google.colab import drive; drive.mount("/content/drive")
DATA_ROOT = "/content/drive/MyDrive/faceblind-va/data"

# 4. Run — all logic is in the package
from perception.detector.train import train
train(config="configs/detector/rfdetr_s_pseudolabel.yaml", data_root=DATA_ROOT, seed=0)
```

- Start from [notebooks/colab_template.ipynb](notebooks/colab_template.ipynb).
- **`GH_TOKEN`**: the repo is private, so each person creates a GitHub **classic** personal access token
  with the `repo` scope and a short expiry, and stores it in Colab/Kaggle Secrets. (Fine-grained tokens
  only work for the repo owner.) It can open all your private repos, so never share it.
- **Colab from VS Code** (Google's Colab extension): Secrets don't work there. Ask for tokens with `getpass`,
  and upload the code as one file made with `git bundle create outputs/faceblind.bundle HEAD`, which
  needs no `GH_TOKEN`. Example: `notebooks/team1/wh-rfdetr-pseudolabel.ipynb`.
- **Fix a bug you find on Colab in the repo, not the notebook**: edit locally, push
  to your branch, `!git pull` in Colab, re-run. Never let code exist only inside a notebook.
- Name notebooks `notebooks/team1/<initials>-<topic>.ipynb`. One owner per notebook, so no merge
  conflicts. Outputs are stripped automatically by the pre-commit hook.
- **Save checkpoints to Drive or W&B as you go.** Colab sessions die; resume from the last checkpoint.
- Same workflow on Kaggle (Add-ons → Secrets) and on AUB HPC (a `sbatch` script that clones, installs,
  and calls the same function).

## 4. Experiments

- **Config-driven.** Every run is fully described by a YAML file in `configs/<component>/` plus a seed.
  To compare models, add configs, not `if` branches.
- **W&B** project `faceblind-va` (team workspace). Each run logs: git commit, config, dataset version,
  seed, metrics, and the checkpoint as a W&B artifact. Name runs `<component>-<variant>-s<seed>`, e.g.
  `rfdetr-al-disagreement-r2-s1`. Tag runs `team-1` / `team-2`.
- **Never log images or video of the staged footage to W&B.** MEVA frames are fine (consented, CC BY).
- **Test sets are frozen.** Nobody tunes on the held-out staged test takes. The split is recorded in
  `data/splits/` (IDs only, no media) and changing it is a decision record.
- **Results that go in the report** must point at a W&B run (and therefore a commit).

## 5. Where things are stored

| What | Where | Why |
|---|---|---|
| Code, configs, schemas, tiny fixtures, split *ID lists* | this repo | versioned, reviewed |
| MEVA clips | streamed from public S3 `s3://mevadata-public-01` via `data/scripts/`, cached on Drive | CC BY 4.0, no need to re-host |
| Staged footage, CVAT exports, labels | shared private Google Drive `faceblind-va/data/` (restricted to the 7 of us) | faces of real people |
| Model weights, checkpoints | W&B artifacts (and Drive for big ones) | tied to the run that made them |
| Experiment metrics | W&B | comparable across people |
| Deployed system | AWS (S3 + EC2), from a GitHub release | Team 1 owns it |

## 6. Weekly rhythm

| When | What | Who |
|---|---|---|
| Daily | merge/rebase `main` into your branch; push at least once | everyone |
| Mon | each team picks the week's issues; check milestone | each team |
| Fri | **full end-to-end run** on the sample clips from latest `main`; create a release if it's a milestone; file issues for whatever broke | integration lead (Team 1) + one Team 2 member |
| Any time | contract change → issue first, both teams review | — |

## 7. Project context files

- Shared rules and context: [AGENTS.md](AGENTS.md) (root) plus `perception/AGENTS.md`,
  `serving/AGENTS.md`, `behavior/AGENTS.md`. The `CLAUDE.md` files only import them.
- Personal settings and notes: `CLAUDE.local.md` or `AGENTS.local.md` in the repo root — gitignored.
- **Shared knowledge goes in a PR.** When you discover something the team needs (a gotcha, a version
  that breaks on V100, a memory number), add a line to the relevant `AGENTS.md` in the PR.
  Decisions go in `docs/decisions/`. Nobody edits `AGENTS.md` outside a PR.
