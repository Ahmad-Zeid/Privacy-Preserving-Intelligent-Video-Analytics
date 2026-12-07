# behavior/ — Team 2 (Behavioral AI & Pattern Recognition)

Owners: `@HananZ29` `@Tia-Charaf` `@mms161`. Root rules in `/AGENTS.md` still apply.

**Job:** `tracks.jsonl` → who owns what, what happened → `ownership.jsonl` + `events.jsonl`
(schemas: `contracts/schemas.py::OwnershipFrame`, `Event`).

**Research question:** given face-blind tracks, can we tell who owns what and what is happening from
motion, pose and interaction alone?

| Subfolder | Content |
|---|---|
| `actions/` | Track-centred clip classifier (pick up, put down, carry, transfer + person-only actions), trained on MEVA ground-truth tracks. Models: keypoint-only from scratch, MViTv2-S (Kinetics), zero-shot Qwen3-VL, late fusion. Ablations: blur vs not (RGB), accuracy by person height, by examples per class |
| `ownership/` | Person–object pair features (hand contact, co-motion, floor distance, relative pose). Models: rules (baseline), GRU per pair, transformer over all pairs |
| `events/` | Config-driven event engine. Reads ownership + actions + tracks, thresholds from `configs/indicators.yaml`, zones from `configs/zones/` |

**Rules specific to behavior:**
- Input is **only** `tracks.jsonl` (plus blurred clips for the RGB model). Never import `perception`.
  Until Team 1's real tracks exist, develop on `contracts/fixtures/` and on MEVA ground-truth tracks.
- Report every ownership/event result **twice**: on hand-corrected tracks (your models alone) and on
  Team 1's system tracks (end to end).
- Event types written to `events.jsonl` must be keys in `configs/indicators.yaml`. New indicator =
  new YAML entry + rule; no thresholds in code.
- Event scoring: match predicted to true events within ±2 s (`defaults.event_match_tolerance_s`).

**Known facts / gotchas** (add to this list via PR as you learn things):
- MEVA has 5–750 examples per activity. Any class under ~50 examples becomes rule-only. Count first.
- Keypoint models degrade on small/low-res people (MEVA actors can be < 100 px tall); report by height.
- Qwen3-VL 8B ≈ 18–19 GB in 16-bit; on a 16 GB card use 4B or 4-bit 8B, and measure.
- VideoMAE weights are CC BY-NC — do not use. MViTv2-S from torchvision is fine.
- Ownership has almost no public benchmark; the staged script-sheet ground truth is the real test set.
- MEVA lists an activity's object **first** in about half of pick up / put down / carry. Find the
  person by type (`types.yml`), never as `actors[0]`. MEVA types are lower case (`person`, `bag`, `other`).
- MEVA scenes are crowded (median 17 other people within ±2 s of an object activity): the nearest
  person is the labelled one in under a third of pairs, so nearness alone is a weak owner signal.
