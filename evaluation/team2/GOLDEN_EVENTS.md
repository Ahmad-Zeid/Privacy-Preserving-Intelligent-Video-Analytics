# Golden behavioral events: the format `evaluation/team2/score.py` reads

Labels for Golden C (actions and events, decision 0008 part C) are scored by

```bash
uv run python -m evaluation.team2.score --true-events golden_events.jsonl \
    --pred-events <run>/events.jsonl --out <run>/event_scores.json
```

`golden_events.jsonl` is one JSON object per line in the `Event` contract
(`contracts/schemas.py`), the same format the pipeline writes. Check it with
`uv run python -m contracts.validate events golden_events.jsonl` before scoring. Labels
stay on the shared Drive, never in git (AGENTS.md rule 2).

| Field | What to write |
|---|---|
| `event_id` | any unique string, e.g. `<clip>-01` |
| `video_id` | exactly the `video_id` the pipeline writes for that clip: `perception.run` uses the video file name without `.r13…` and without the extension, unless `--video-id` is given. Events are matched only within the same `video_id` |
| `type` | one of the keys of `configs/indicators.yaml`: `unattended_object`, `abandoned_object`, `handoff`, `taken_by_non_owner`, `object_left_in_zone`, `restricted_zone_entry`, `loitering` |
| `t_start`, `t_end` | seconds from the start of the video (`t_end` ≥ `t_start`). **`t_start` is what is scored**: a prediction matches when it starts within ±`defaults.event_match_tolerance_s` (2 s) of it. Use the moment the indicator's definition becomes true (e.g. unattended: when the owner is far enough away and the object rests, not when 10 s have passed) |
| `persons`, `objects` | track ids if known, else `[]`. Not used for matching today |
| `zone` | zone name from `configs/zones/<camera>.yaml` for zone events, else `null` |
| `confidence` | `1.0` |
| `evidence` | `{"rule": "human_label"}`; optional `"values": {"annotator": "…", "note": "…"}` |

Example line:

```json
{"event_id": "example-01", "video_id": "example_clip", "type": "abandoned_object", "t_start": 235.0, "t_end": 260.0, "persons": [], "objects": [], "zone": null, "confidence": 1.0, "evidence": {"rule": "human_label", "values": {"note": "bag left by the bench"}}}
```

Notes:

- Label every occurrence of every type in each clip you label, and keep a list of the clips
  labeled, including those with no event: predictions on them are false positives. The scorer
  warns when a clip has predictions but no labels; for a clip you labeled as empty that is
  expected, for any other clip it means it was not labeled and should be left out of the run.
- A handoff that ends with the receiver walking off is one `handoff`, not also a
  `taken_by_non_owner`; an unattended stretch that becomes abandoned is one of each (the engine
  reports both).
- Label from the definitions in `configs/indicators.yaml`, not from the pipeline's output, so
  the labels do not depend on the rules being evaluated.
- Golden is for final scoring only: no threshold or model is chosen on it (decision 0010).
