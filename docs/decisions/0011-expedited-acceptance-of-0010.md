# 0011 — Accept 0010 with one approval from each team

- **Status:** Proposed
- **Date:** 2026-12-13
- **Deciders:** @HananZ29 (proposes), @mms161, @nour-sakr; @Tia-Charaf and Team 1 informed
- **Affects:** joint
- **Amends:** 0010 (its Approvals section only)

## Context
0010 lets Team 2's action models be scored once on the test split. It becomes Accepted only when all
five rows of its approval table are approved. On 2026-12-13, three days before the course deadline,
only P1 has approved. The test run is the last missing piece of P1 (A6, A8, B1, C1–C3 on test) and of
P2's test table. Every safeguard the run needs is already committed and does not depend on the number
of approvers:
- model, window and fusion weight frozen and committed before any test file is read (`a01e56c`, 0010
  rule 1, enforced by `behavior/actions/final_eval.py`);
- one scoring run per model, reruns only for a bug, reported with the reason (rule 2);
- results overall, per class, per site, without the two hand-picked clips, with clip-level bootstrap
  intervals (rule 3);
- golden labels never used by the action models, and the reverse (rule 4).

The decision log asks for agreement from both teams on anything touching data or workflow
(`docs/decisions/README.md`). One member of each team who owns what the test run touches meets that
rule: the owner of the split (@mms161, Team 2) and the owner of the golden set the test split contains
(@nour-sakr, Team 1).

## Decision
0010 becomes **Accepted** when @HananZ29, @mms161 and @nour-sakr have approved it in its table.
@Tia-Charaf and Team 1's leads are informed and may object before the test run starts; an objection
puts 0010 back to Proposed. Nothing else in 0010 changes, and the gate stays as it is:
`final_eval.py` scores test only when 0010's Status line reads Accepted.

## Consequences
- Easier: the one test run can happen before the deadline.
- Harder: two of the original approvers only get the chance to object, not a veto in advance.
- Must do: whoever sets 0010 to Accepted links the approvals (PR review or message) in the PR that
  changes the Status line, and records the date in 0010's table.
