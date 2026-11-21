# 0002 — One repo, trunk-based workflow, no `dev` branch

- **Status:** Accepted
- **Date:** 2026-11-21
- **Deciders:** @Ahmad-Zeid (repo setup); open to revision by either team
- **Affects:** joint

## Context
Seven people, five weeks, training on Colab/Kaggle/HPC. A `main` + `dev`
(GitFlow-style) model protects production from in-progress work, but here there is no production to
protect until the demo, and an extra integration branch doubles merge work and drift.

## Decision
- One repository. `main` is the only long-lived branch; it is protected (PR, 1 approval, CODEOWNERS
  review, CI green, no force-push).
- Short-lived branches with any clear name (e.g. `ahmad/head-blur`), squash-merged within days.
- Milestones and deployments are **GitHub releases** (`v1-e2e`, `freeze`, `course-final`,
  `airbus-demo`), created by the integration lead.
- Full end-to-end run on `main` every Friday.

## Consequences
- `main` must always work, so CI must stay fast and meaningful (CPU-only tests, fixtures).
- Half-finished features merge behind config flags rather than living on long branches.
- If the professor wants one repo per team at submission: `git subtree split --prefix=behavior`.
