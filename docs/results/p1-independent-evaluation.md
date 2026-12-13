# P1 independent test evaluation: protocol and deviation

**Mode:** independent P1 evaluation
**Owner:** @HananZ29 (P1). **Date:** 2026-12-13. **Status of this document:** P1's own record. It is
not a decision record, does not amend 0010 or 0011, and records no one's approval.

## Why
Decision 0010 sets out how Team 2's action models may be scored on the test split. It is
**Proposed**:
- approved by @HananZ29 (P1, 2026-12-11, re-confirmed 2026-12-13);
- approved by @mms161 (P2, 2026-12-13, her commit 8ad336b);
- pending: @Tia-Charaf, @nour-sakr and Team 1.

Amendment 0011 is also Proposed. The course deadline is 2026-12-16. P2 has already scored her
frozen RGB model on test (2026-12-13 18:26, before acceptance). P1 runs its own frozen keypoint model
on test under the same rules, as an **independent evaluation**, and reports it as such.

## The one deviation
Test poses are extracted and test is scored while 0010's Status line reads Proposed. The team gate
(`behavior/actions/final_eval.py::require_accepted`) is not changed. The independent mode
(`behavior/actions/independent_eval.py`) replaces it only inside the evaluation process that asks
for it (`P1_EVAL_MODE=independent`, Kaggle sequences `test-poses-independent` and
`final-eval-independent`). The decision's real status at run time is recorded.

## Kept exactly (0010 rules 1–4)
1. **Frozen first.** The models and settings were all chosen on val and committed before any test
   pose was extracted:
   - checkpoints: `W32-s{0,1,2}/best.pt`, frozen 2026-12-11;
   - window: 32 points, no thinning;
   - fusion weight: 0.5 per seed, frozen 2026-12-13 in `configs/actions/p1_final.yaml`.

   The mode still runs `require_frozen` for the weights. Each seed is re-scored on val and must
   reproduce the study's `val_probs.npz` (atol 0.001).
2. **One scoring run.** The notebook refuses a second launch once a finished `final.json` exists
   in `results/p1-independent/`. A rerun is allowed only to fix a bug, and is reported with its
   reason.
3. **Reporting** (by `test_compare`):
   - overall, per class, per site and per person height;
   - without the two hand-picked clips, and without all 101 golden clips;
   - clip-level bootstrap 95 % intervals;
   - each model's full set, plus the shared windows.
4. **Separation.** No golden label is used by any action model, and no action output is used to make
   golden labels.

Also unchanged:
- the manifest is v2 (sha256 `69ff8212…`, pinned);
- test poses use the same extractor and settings as train/val, in their own folder;
- no threshold, weight or model is chosen on test.

## How the results are marked
- **Results folder:** `results/p1-independent/<timestamp>/`, never `results/p1-final/`.
- **PROTOCOL_DEVIATION.json** in every results folder records:
  - mode, `official: false`;
  - the decision's status at run time;
  - this document's sha256;
  - the commit.
- **Test pose extraction:** `extraction.json` carries the same record.
- **In the report:** every test number is labelled "independent P1 evaluation (decision 0010 not
  accepted at run time)".

## If 0010 is later accepted
The models are frozen and deterministic. An official run would re-score the same checkpoints on the
same poses, which would be a second test scoring. The team decides whether to adopt this run's saved
probabilities as the official ones, or to discard them. This document does not decide that.

## Launch record (recovery steps)

The test is scored once. A launch that stops before scoring does not count as that once. The
notebook's guard refuses a new evaluation only if a `results/p1-independent/*/final.json` with a
summary exists.

| Launch | Commit | Stopped at | Test scored? | Drive state |
|---|---|---|---|---|
| `test-poses-independent`, 2026-12-13 19:44 | `854f733` | finished | no (poses only) | 5,463 / 5,463 test poses, verified against manifest v2 |
| `final-eval-independent` #1, 2026-12-13 | `1ee20d4` | driver set-up, before the sequence started | no | no run folder, no `results/p1-independent` |
| `final-eval-independent` #2, 2026-12-13 23:09 | `6f84b00` | cell 4 (gate): `manifests/meva_windows_v2.jsonl` not pulled | no: stopped before the pose cache, the results folder and any model | `results/p1-driver/20261213-230948-final-eval-independent-kaggle/` (status + executed notebook); no `results/p1-independent` |

- **Cause of #2:** the sequence's pull list in `configs/actions/kaggle.yaml` lacked `manifests`. The
  official `final-eval` had the same gap. Both now pull it. A test checks that every sequence pulls
  the `p1_final.yaml` paths its notebooks read.
- **Before relaunching**, the whole notebook was run locally on the pulled data, with every test
  probability replaced by random numbers. The keypoint model was never run on test. P2's and
  Qwen's test files were replaced in a sandbox copy, and the sandbox outputs were deleted afterwards.
- **What the local run checked:**
  - all cells run;
  - val re-check within 2.4e-6 of the study for the three seeds (val macro-F1 0.7235 ± 0.0031);
  - 5,463 test windows shared with P2, none dropped, and the frozen fusion weight confirmed;
  - all 400 Qwen windows present for every model.
