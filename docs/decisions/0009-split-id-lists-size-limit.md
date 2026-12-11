# 0009 — 2 MB file limit, for split ID lists

- **Status:** Proposed — needs both teams (`.github/` owner @Ahmad-Zeid; data owner @mms161)
- **Date:** 2026-12-07
- **Deciders:** @HananZ29 (proposer), @mms161, @Ahmad-Zeid
- **Affects:** joint
- **Amends:** 0003, the "1 MB pre-commit limit" only; everything else in 0003 stands.

## Context
0003 allows split ID lists in git and caps files at 1 MB. P2's frozen MEVA split v1
(`data/splits/train.csv`, IDs and frame spans only, no media) is 1,736 KB, so CI's large-file step
fails on every PR that contains it. The pre-commit hook was already raised to 2 MB (`47bb535`), but
CI still checked 1 MB, so the two limits disagreed.

## Decision
One limit of 2 MB, in both places: `.pre-commit-config.yaml` (`--maxkb=2000`) and the CI
"Block media, weights and large files" step (`du -k` > 2000). The media and weights extension block
is unchanged.

## Consequences
- The split CSVs stay in git as the single source of truth; nothing else changes.
- Any non-media file between 1 and 2 MB is now accepted; reviewers still reject data dumps.
- Alternative not taken: splitting `train.csv` into parts under 1 MB (changes P2's loader).
