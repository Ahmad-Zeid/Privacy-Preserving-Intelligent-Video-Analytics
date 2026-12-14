# 0010 — Team 2 action models: when and how the test split may be scored

- **Status:** Proposed
- **Date:** 2026-12-08
- **Deciders:** @HananZ29 (proposes), @mms161, @Tia-Charaf, @nour-sakr (0008), Team 1
- **Affects:** joint

## Context
P2's action split (`data/splits/`, v2 at df71769) splits MEVA clips by date and
start hour. Its test part is 5,464 windows from 200 clips; 4,245 of them (77.7 % of all test windows; 94.8 % of the 6 original classes' 3,206; denominators in the P1 audit, H2) come from the 101
golden clips of decision 0008 (detection frames, tracking windows, and 2 event clips chosen by
hand: 303 windows). Train and val contain no golden clip. Without the golden clips 1,219 test
windows remain, 86 % of them enter/exit, with 14 carry and 14 transfer, too few to score six of the
eight classes. Nobody has scored an action model on test yet. Golden labels are Team 1's boxes and
tracks and Team 2's event labels; the action labels are MEVA's own.

## Decision
Team 2's action models (keypoint, RGB, fusion) are scored **once** on the full test split, golden
clips included, under these rules:
1. **Frozen first.** Model, window length, fusion weight and any threshold are chosen on val and
   committed before test poses or crops are extracted; the commit hash goes with the scores.
2. **One scoring run per model.** A rerun only to fix a bug, reported with the reason.
3. **Reporting.** Overall, per class, per site, and without the two hand-picked event clips (0008
   part C); 95 % intervals from a clip-level bootstrap (clips resampled, not windows).
4. **Separation.** Action models never use golden labels; action outputs are never used to make
   golden labels. Event scoring on the golden event clips stays as in 0008.

## Consequences
- Easier: one test set for every Team 2 model, large enough per class; the test split stays as P2
  froze it.
- Harder: the golden clips serve two evaluations, so their scores are not independent of the
  detection and tracking scores on the same footage; the report says so.
- Must do: keep test extraction out of every development notebook (P1's configs already list only
  train and val), and add the bootstrap to the final evaluation.

## Approvals
Status becomes **Accepted** only when every row below is approved. Until then test poses and test
scores are refused by `behavior/actions/final_eval.py`, which reads the Status line above.

| Who | Role | Approval |
|---|---|---|
| @HananZ29 | P1 (keypoint model), proposer | **Approved 2026-12-11**; re-confirmed 2026-12-13: authorises the one scoring run as soon as the Status is Accepted |
| @mms161 | P2 (RGB, VLM; owner of the split) | **Approved 2026-12-13** (P2's test crops were extracted during data prep but never scored or viewed; the RGB model was chosen on val only) |
| @Tia-Charaf | P3 (ownership, events, scorer) | pending |
| @nour-sakr | golden set owner (0008) | pending |
| Team 1 (@Ahmad-Zeid or @wardhashish for the team) | joint decision; golden clips also serve detection and tracking | pending |

An amendment that lowers the approvals needed to one member of each team is proposed in
[0011](0011-expedited-acceptance-of-0010.md); until it is accepted, this table stands.
