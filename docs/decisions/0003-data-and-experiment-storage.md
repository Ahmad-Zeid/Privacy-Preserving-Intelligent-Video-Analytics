# 0003 — Data, weights and experiment storage

- **Status:** Accepted
- **Date:** 2026-11-21
- **Deciders:** @Ahmad-Zeid (repo setup); open to revision by either team
- **Affects:** joint

## Context
Staged footage shows real faces of consenting classmates. Training happens on
Colab, Kaggle and AUB HPC, by seven people, so results must be comparable and traceable.

## Decision
- **Git:** code, configs, schemas, tiny synthetic fixtures, and split ID lists only. No video, frames,
  crops, datasets, weights or pipeline outputs (enforced by `.gitignore` and a 1 MB pre-commit limit).
- **Shared private Google Drive** `faceblind-va/data/`: staged footage, CVAT exports, labels, cached
  MEVA clips. Access restricted to the seven team members.
- **MEVA:** pulled from public S3 by scripts in `data/scripts/`.
- **Weights & Biases** team workspace, project `faceblind-va`: every run's config, git commit, seed,
  metrics; checkpoints as artifacts. No staged-footage media ever logged.

## Consequences
- Someone must create the Drive folder and W&B team and invite everyone (see setup issue).
- A result is reportable only if it links to a W&B run.
