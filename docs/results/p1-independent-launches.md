# P1 independent test evaluation: launch record

Companion to [p1-independent-evaluation.md](p1-independent-evaluation.md). That file is kept unchanged because every run stamps its sha256.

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
