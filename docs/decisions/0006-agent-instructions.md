# 0006 — How project context is shared

- **Status:** Accepted
- **Date:** 2026-11-21
- **Deciders:** @Ahmad-Zeid (repo setup); open to revision by either team
- **Affects:** joint

## Context
Seven people, each with their own tools. Without shared written rules, work drifts: different
conventions, forbidden licenses, edits to the other team's code, hard-coded thresholds.

## Decision
- **`AGENTS.md` at the root is the single shared source of truth** (tool-agnostic). `CLAUDE.md` only
  imports it (`@AGENTS.md`) so Claude Code sees the same text.
- **Per-team `AGENTS.md`** in `perception/`, `serving/`, `behavior/` (each with a `CLAUDE.md` that
  imports it) for team-specific context and gotchas.
- **Decisions go in `docs/decisions/`**, not appended to AGENTS.md, so the context file stays short and
  merge conflicts stay rare. AGENTS.md links to the log.
- **Tasks/status live in GitHub Issues**, not in any context file.
- **Personal config** (`CLAUDE.local.md`, `AGENTS.local.md`, `.claude/settings.local.json`) is
  gitignored.
- AGENTS.md files change only through PRs; root AGENTS.md changes need one approval from each team.

## Consequences
When an agent learns something the team needs, it goes into the PR as a line in the relevant
AGENTS.md or a new decision record.
