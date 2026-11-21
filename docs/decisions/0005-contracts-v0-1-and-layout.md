# 0005 — Contracts draft v0.1, and `evaluation/` instead of `eval/`

- **Status:** Proposed — needs one approval from each team to become Accepted
- **Date:** 2026-11-21
- **Deciders:** pending
- **Affects:** joint

## Context
The schema freeze planned for Nov 12 did not happen in the repo. Both teams need a concrete format now.

## Decision
- `contracts/schemas.py` v0.1 implements the planning proposal (planning notes §4) as Pydantic models,
  with strict validation (unknown fields rejected), plus fixtures and a validator CLI.
- Change from the proposal: `events.team` removed, since Team 2 now produces all events.
- The agreed layout's `eval/` folder is named `evaluation/`, because `import eval` shadows Python's
  built-in `eval` (same reasoning that removed `platform/`).

## Consequences
Once accepted, contract changes follow `contracts/README.md` (issue first, both teams approve).
