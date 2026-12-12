# P1 research figures (kept out of git in this repository)

This repository's CI blocks every `.png` and decision 0003 keeps generated outputs out of git, so
the four P1 charts are not committed here. A narrow exception would need both teams (CI is
`/.github/`, owned by @Ahmad-Zeid; root rules are joint); the team2 repository carries it as its
decision 0012. The files stay in this folder on disk (ignored by git) and are kept in:

- personal Drive: `results/p1-figures/` (uploaded 2026-12-11, byte-identical copies)
- local reporting folder: `outputs/p1-figures/`

| File | Generator | Data (val only) | Shows |
|---|---|---|---|
| `p1_fig1_configurations.png` | `behavior/actions/study_report.py` `figures` | `runs/study-v2/rtmpose-m-v2/W*-s*/study_v2.json` | every configuration, annotated vs full windows, each seed and the mean |
| `p1_fig2_full_windows_per_class.png` | same | same | W32 base per-class accuracy, annotated vs full windows (mean ± SD) |
| `p1_fig3_person_height.png` | same | same | W32 base macro-F1 per person-height bin, with n |
| `p1_fig4_crop_tradeoff.png` | same | same | crop − base per condition, paired by seed |

SHA-256 of the reported versions (200 dpi, matplotlib 3.11.2):

| File | SHA-256 |
|---|---|
| `p1_fig1_configurations.png` | `cf18cf4951948c498f15d3c1feaf224d751cf5bfec8142cf146dcf6f3d704fa2` |
| `p1_fig2_full_windows_per_class.png` | `a01808230968e24e0c970e7673a5c7d4b96c2b8eef1b0911f284b6ceb2ae2737` |
| `p1_fig3_person_height.png` | `2cede751713e3ae093ae71caf868d37f0e816723041f41786942fb39792a1c1a` |
| `p1_fig4_crop_tradeoff.png` | `8fefdebcdbabe1a6c05275c97b28ab64d0be53c1c404a36e167a0d59c9fd0d61` |

Regenerate (seconds, CPU) from a local copy of the study's run folders on Drive:

```bash
uv run --extra behavior python -c "from behavior.actions.study_report import figures; figures('<study copy>', 'docs/results/figures')"
```
