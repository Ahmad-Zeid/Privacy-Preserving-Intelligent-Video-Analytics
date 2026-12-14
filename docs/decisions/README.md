# Decision log

One file per decision, numbered. A decision record is short: context, decision, consequences.
Once **Accepted** it is not edited; to change it, write a new record that says `Supersedes: NNNN` and
mark the old one `Superseded by: MMMM`. If a decision changes a rule in `AGENTS.md`, update `AGENTS.md`
in the same PR.

To add one: copy `0000-template.md` to the next number, open a PR with the `decision` label. Team-only
decisions need agreement from that team; anything touching contracts, configs, data or workflow needs
agreement from both teams.

| # | Decision | Status |
|---|---|---|
| [0001](0001-pipeline-team-split.md) | Split teams along the pipeline (Team 1 → tracks, Team 2 → ownership + events) | Accepted |
| [0002](0002-one-repo-trunk-based.md) | One repo, PRs into `main`, short-lived branches, no `dev` branch | Accepted |
| [0003](0003-data-and-experiment-storage.md) | No data/weights in git; Drive for data, W&B for runs and weights | Accepted |
| [0004](0004-model-and-dataset-licenses.md) | Allowed and forbidden models/datasets (licenses) | Accepted |
| [0005](0005-contracts-v0-1-and-layout.md) | Contracts draft v0.1; `evaluation/` instead of `eval/` | Proposed — approved by @HananZ29; pending @mms161, @Tia-Charaf, @nour-sakr, Team 1 |
| [0006](0006-agent-instructions.md) | AGENTS.md is the shared source of project context; personal config stays local | Accepted |
| [0007](0007-team1-work-split.md) | Team 1 work split: two workstreams (detection, identity), four roles P1–P4 | Accepted |
| [0008](0008-golden-test-set-sampling.md) | Golden test set: seeded sample stratified by site (100 detection frames, 6 tracking windows) + 2 chosen event clips | Proposed — approved by @HananZ29; pending @mms161, @Tia-Charaf, @nour-sakr, Team 1 |
| [0009](0009-split-id-lists-size-limit.md) | One 2 MB file limit (pre-commit and CI) so split ID lists fit; amends 0003's 1 MB | Proposed — approved by @HananZ29; pending @mms161, @Tia-Charaf, @nour-sakr, Team 1 |
| [0010](0010-team2-action-test-eligibility.md) | Team 2 action models scored once on the full test split (golden clips included) after freezing on val; reported with and without the hand-picked clips | Proposed — approved by @HananZ29, @mms161; pending @Tia-Charaf, @nour-sakr, Team 1 |
| [0011](0011-expedited-acceptance-of-0010.md) | Accept 0010 with one approval from each team (split owner + golden-set owner) | Proposed — approved by @HananZ29; pending @mms161, @nour-sakr |
