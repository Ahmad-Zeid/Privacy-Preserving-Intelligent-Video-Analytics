# 0001 — Split the two teams along the pipeline

- **Status:** Accepted
- **Date:** 2026-11-21 (agreed by the team after the Nov 10 proposal)
- **Deciders:** all 7
- **Affects:** joint

## Context
The professor requires two separately graded teams on one Airbus project. Options compared in
`docs/team-split-plan.md` §2: pipeline split, custody/behavior split, or two separate systems.

## Decision
Pipeline split (option A).
- Team 1, Video AI & System Integration (`@Ahmad-Zeid` `@wardhashish` `@nour-sakr` `@rozanwehbe`):
  video → face-blind tracks; annotation pipeline, detector, head blur, tracking, re-ID, API, dashboard.
- Team 2, Behavioral AI & Pattern Recognition (`@HananZ29` `@Tia-Charaf` `@mms161`):
  tracks → ownership + events; action recognition, owner linking, event engine.
- The only interface is `tracks.jsonl` → `ownership.jsonl` + `events.jsonl` (`contracts/`).

## Consequences
- Every folder has exactly one owning team (`.github/CODEOWNERS`).
- Team 2 must never wait on Team 1: it trains on MEVA ground-truth tracks and develops against
  `contracts/fixtures/` until tracks v0 exist.
- Team 2 reports results on corrected tracks and on system tracks.
