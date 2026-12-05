# serving/ — Team 1 (Video AI & System Integration)

Owners: `@Ahmad-Zeid` `@wardhashish` `@nour-sakr` `@rozanwehbe`. Root rules in `/AGENTS.md` still apply.

**Job:** run the whole pipeline on an uploaded clip and show the result.

**Area owners** (`docs/decisions/0007-team1-work-split.md`): `api/` and `dashboard/` → P1 (`@wardhashish`);
`pipeline/` → P4 (`@Ahmad-Zeid`). The full pipeline run on the golden test set happens every Friday,
rotating P1 → P4.

| Subfolder | Content |
|---|---|
| `pipeline/` | End-to-end runner: video → `perception` → `tracks.jsonl` → `behavior` → `ownership.jsonl` + `events.jsonl` → annotated video. Calls each stage through its file contract, so either side can be swapped |
| `api/` | FastAPI + a background worker, one video at a time (`python -m serving.api`, settings in `configs/serving.yaml`). Endpoints: `POST /jobs` (direct upload for now; presigned S3 upload on AWS), `GET /jobs/{id}`, `/jobs/{id}/events`, `/ownership`, `/tracks`, `/video` |
| `dashboard/` | One static page served by the API at `/`: upload, the annotated video, events (click to jump there) and an ownership timeline per object |

**Rules specific to serving:**
- `pipeline/` is the **only** place that imports both `perception` and `behavior`. It glues them by
  file paths/JSONL, and validates every intermediate file with `contracts.validate`.
- Deploy from a GitHub release (a tagged commit), not a branch. Record the release name in the deployment.
- AWS: m7i-flex.large (CPU) + S3. S3 lifecycle rule deletes uploads after 7 days (privacy). Stop
  instances when idle. $20 budget alarm. AWS keys only in env vars / AWS profiles, never in code.
- Measure throughput (frames/s, cost per video-minute) rather than assume it; it's a reported metric.
