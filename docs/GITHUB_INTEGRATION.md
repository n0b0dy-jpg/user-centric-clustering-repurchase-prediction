# Integrating Member C into the Team Repository

## Suggested repository layout

```text
.
├── data/
│   └── splits/
│       ├── train_70.csv
│       ├── val_15.csv
│       └── test_15.csv
├── docs/
│   ├── DATA_DICTIONARY.md
│   ├── GITHUB_INTEGRATION.md
│   ├── MEMBER_C_METHODS.md
│   └── REPRODUCIBILITY.md
├── outputs/
│   ├── clustering/
│   └── mlp/
├── src/
│   ├── clustering/
│   ├── evaluation/
│   └── prediction/
├── tests/
├── requirements.txt
└── README.md
```

## Integration rules
- Keep Member A's data-preparation scripts and split files as the single source of truth.
- Keep Member B's baseline models in their own module; do not overwrite them.
- Member C's code consumes the three customer-level splits and adds cluster features, then trains the MLP ablations.
- Avoid committing duplicate copies of the same dataset under multiple folders.
- Do not commit temporary notebooks, virtual environments, cache folders, or local absolute paths.
- If the team already has a different folder structure, move these modules into the corresponding existing directories and update the commands in README.

## Suggested commit sequence
1. `feat: add leakage-safe RFM customer clustering`
2. `feat: add PyTorch MLP feature ablations`
3. `docs: add methodology and reproducibility notes`
4. `test: add input and leakage checks`

Before merging, run `python -m pytest -q` and both pipeline commands from the repository root.
