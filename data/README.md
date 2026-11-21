# data/ — scripts only, never data

This folder holds **scripts and ID lists**, never media, datasets, labels or weights.

| Path | Content |
|---|---|
| `scripts/` | Download / selection scripts, e.g. pull chosen MEVA clips from `s3://mevadata-public-01` (`--no-sign-request`) into `$DATA_ROOT/meva/` |
| `splits/` | Train/val/test **ID lists** (clip or take IDs). The held-out staged test split is frozen; changing it needs a decision record |

Where the data actually lives: shared private Google Drive `faceblind-va/data/` (mounted at
`$DATA_ROOT`). Layout:

```
$DATA_ROOT/
├── meva/            # selected MEVA clips + KPF annotations (CC BY 4.0)
├── mevid/           # MEVID crops (Team 1 re-ID)
├── staged/          # our recordings — REAL FACES, never leave this Drive
│   ├── raw/
│   └── script_sheet.csv
└── labels/          # CVAT exports, pseudo-labels
```

Never use MEVA `drop-4-hadcv22`.
