## What and why

Closes #

## Team / area
- [ ] Team 1 (`perception/`, `serving/`)
- [ ] Team 2 (`behavior/`)
- [ ] Joint (`contracts/`, `configs/`, `evaluation/common|e2e/`, `AGENTS.md`, root) → **needs one approval from each team**

## How I checked it
<!-- Tests added/updated, `make check` output, W&B run link for experiments, sample output validated with `python -m contracts.validate`. -->

## Checklist
- [ ] `make check` passes locally
- [ ] I read the whole diff myself
- [ ] No data, frames, video, weights, outputs, or secrets committed
- [ ] No forbidden models/datasets (Ultralytics, VideoMAE weights, RF-DETR XL/2XL, Market/MSMT/Duke); any new model/dataset has its license stated below
- [ ] Thresholds, paths and hyperparameters are in config, not code
- [ ] Contracts untouched — or a contract-change issue exists and both teams approve
- [ ] If this changes a rule or a decision: `AGENTS.md` / `docs/decisions/` updated in this PR
- [ ] New learnings the team needs are added to the relevant `AGENTS.md`

## Licenses of new dependencies / models (if any)
