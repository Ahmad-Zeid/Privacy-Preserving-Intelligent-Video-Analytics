# contracts/ — the interface between the teams (JOINT)

```
Team 1 (perception/)  ──► tracks.jsonl ──►  Team 2 (behavior/)  ──► ownership.jsonl, events.jsonl
                                                                          │
Team 1 (serving/: API + dashboard)  ◄─────────────────────────────────────┘
```

| File | Written by | Model in `schemas.py` | One record per |
|---|---|---|---|
| `tracks.jsonl` | Team 1 | `TracksFrame` → `Track` | sampled frame |
| `ownership.jsonl` | Team 2 | `OwnershipFrame` → `ObjectOwnership` | sampled frame |
| `events.jsonl` | Team 2 | `Event` | event |

`fixtures/*.sample.jsonl` are tiny hand-written examples. They are what each team builds and tests against
before the other team's real output exists, and CI validates them on every PR.

Validate any output file:

```bash
uv run python -m contracts.validate tracks outputs/<video>/tracks.jsonl
```

## Status: draft v0.1

The fields follow the proposal in `docs/background/planning-notes-2026-11-10.md` §4, with one change:
`events.team` was dropped, because under the pipeline split Team 2 produces every event.
**Both teams must confirm v0.1 (or amend it) before it counts as frozen.** Record the freeze as a
decision in `docs/decisions/`.

## Changing a contract

Changes break the other team's code, so:

1. Open an issue with the **Contract change** template first. Say who is affected and how.
2. PR touches `schemas.py`, the fixtures, and the tests together, and bumps `SCHEMA_VERSION`.
3. **One approval from each team** (CODEOWNERS can only require "one of the owners", so the second
   team's approval is enforced by the PR checklist — reviewers, don't merge without it).
4. Add a line to `docs/decisions/` if the change is more than a typo.

Prefer **adding an optional field** over renaming or removing one: optional fields don't break readers.
