# How we work

Seven people, two teams, five weeks. The process below exists to keep `main` working and stop the
two teams from stepping on each other. Rules everyone must
follow are in [AGENTS.md](AGENTS.md); this file is the how-to.

## 1. Branches: trunk-based, no `dev`

```
main  ──●────●─────●──────●────●──►   always green, protected, tagged at each milestone
         \  /       \    /
  t1/rfdetr-pseudolabel  t2/gru-ownership      (live 1–3 days, then squash-merged)
```

- **`main` is the only long-lived branch.** It's protected: no direct pushes, PR + 1 approval + green CI.
- **Short-lived branches** off `main`: `t1/<topic>`, `t2/<topic>`, `joint/<topic>`. Merge within a few
  days; rebase or merge `main` into yours daily so you never drift.
- **Milestones are tags, not branches**: `v0-tracks`, `v1-e2e`, `freeze`, `course-final`, `airbus-demo`.
  The AWS deployment runs a tag, so "what's deployed" is always a fixed commit.
- **Why no `dev` branch?** It earns its keep when something in production must be protected from
  in-progress work. Here, CI on every PR already guarantees `main` works, tags pin what's deployed and
  what each experiment ran on, and a `dev → main` hop would just double the merge work and the drift
  over five weeks. If you need a stable reference, use a tag.
- Unfinished but mergeable work: merge it behind a config flag (`enabled: false`) rather than letting a
  branch live for a week.

## 2. Issues, PRs, reviews

1. **Issue first.** Every task is a GitHub issue with a team label (`team-1`, `team-2`, `joint`), a
   type label (`experiment`, `feature`, `bug`, `data`, `docs`), an assignee, and a milestone. Use the
   templates. Experiments use the **Experiment** template (hypothesis, config, metric, compute).
2. **Branch** from up-to-date `main`. Link the issue in the PR (`Closes #12`).
3. **PR** using the template. Keep it small: one concern, aim for < 400 changed lines.
4. **CI** (`make check`: ruff + pytest) must be green.
5. **Review.** CODEOWNERS requests the right team automatically. Reviewer checks the PR checklist,
   especially: no data/weights, no forbidden licenses, contracts untouched (or properly reviewed),
   thresholds in config.
6. **Squash-merge**, delete the branch.

**Joint folders** (`contracts/`, `configs/`, `evaluation/common|e2e/`, root files): one approval from
**each** team. GitHub can only enforce "one of the owners", so the second approval is on the reviewer's
honour — don't merge without it.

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
BRANCH = "t1/rfdetr-pseudolabel"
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
- **`GH_TOKEN`**: the repo is private, so each person creates a GitHub fine-grained personal access
  token with read-only *Contents* access to this repo only, and stores it in Colab/Kaggle Secrets.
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
| Deployed system | AWS (S3 + EC2), from a git tag | Team 1 owns it |

## 6. Weekly rhythm

| When | What | Who |
|---|---|---|
| Daily | merge/rebase `main` into your branch; push at least once | everyone |
| Mon | each team picks the week's issues; check milestone | each team |
| Fri | **full end-to-end run** on the sample clips from latest `main`; tag if it's a milestone; file issues for whatever broke | integration lead (Team 1) + one Team 2 member |
| Any time | contract change → issue first, both teams review | — |

## 7. Project context files

- Shared rules and context: [AGENTS.md](AGENTS.md) (root) plus `perception/AGENTS.md`,
  `serving/AGENTS.md`, `behavior/AGENTS.md`. The `CLAUDE.md` files only import them.
- Personal settings and notes: `CLAUDE.local.md` or `AGENTS.local.md` in the repo root — gitignored.
- **Shared knowledge goes in a PR.** When you discover something the team needs (a gotcha, a version
  that breaks on V100, a memory number), add a line to the relevant `AGENTS.md` in the PR.
  Decisions go in `docs/decisions/`. Nobody edits `AGENTS.md` outside a PR.
