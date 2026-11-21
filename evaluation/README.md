# evaluation/

| Folder | Owner | Content |
|---|---|---|
| `common/` | Joint | Shared utilities: temporal event matching (±2 s), box/track matching, metric helpers. Both teams import these so numbers are comparable |
| `team1/` | Team 1 | Detection mAP vs labeled frames, labeling time, re-ID mAP/Rank-1, tracking IDF1/HOTA (TrackEval) |
| `team2/` | Team 2 | Action accuracy/AP per class, owner accuracy and time-to-correct-owner, event P/R/F1 |
| `e2e/` | Joint | End-to-end: event P/R/F1 on staged test + MEVA, throughput, cost per video-minute |

Evaluation code must be tested (`tests/`): a wrong metric silently corrupts the report.
