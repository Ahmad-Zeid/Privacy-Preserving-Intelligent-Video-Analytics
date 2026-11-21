# Face-Blind Video Analytics (Airbus × AUB Advanced ML)

A proof-of-concept video analytics pipeline that detects people and objects, links each object to its
owner, and flags events such as an abandoned object, a handoff, or restricted-zone entry — **without
facial recognition**. Heads are blurred before any model sees a frame.

Built by two teams for the AUB Advanced Machine Learning course (Fall 2026), as an industry project with
Airbus.

| | Team 1 — Video AI & System Integration | Team 2 — Behavioral AI & Pattern Recognition |
|---|---|---|
| Builds | detection, head blurring, tracking, re-ID, API, dashboard | object-to-owner linking, action recognition, event engine |
| Code | [`perception/`](perception) [`serving/`](serving) | [`behavior/`](behavior) |

The teams connect through three JSON Lines files defined in [`contracts/`](contracts).

## Start here

1. Read [AGENTS.md](AGENTS.md) — shared project context and rules.
2. Read [CONTRIBUTING.md](CONTRIBUTING.md) — branches, PRs, Colab/Kaggle, experiments.
3. Set up:

```bash
git clone https://github.com/Ahmad-Zeid/Privacy-Preserving-Intelligent-Video-Analytics.git
cd Privacy-Preserving-Intelligent-Video-Analytics
make setup          # needs uv: https://docs.astral.sh/uv/
make check
```

## Docs

- [Project scope](docs/project-scope.md) · [Team split and rationale](docs/team-split-plan.md)
- [Decision log](docs/decisions/README.md)
- [Planning notes (datasets, licenses, compute, event rules)](docs/background/planning-notes-2026-11-10.md)

## Data and credits

No data or model weights are stored in this repository. We use
[MEVA](https://mevadata.org) (CC BY 4.0) and MEVID, plus our own staged footage recorded with consent.
SAM 3 is used under the SAM License.
