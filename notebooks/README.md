# notebooks/

Thin drivers for Colab, Kaggle and quick exploration. **All reusable logic goes in the packages**
(`perception/`, `behavior/`, `serving/`, `evaluation/`); a notebook clones the repo, installs it, sets
paths and secrets, and calls functions. See CONTRIBUTING.md §3.

- Start from `colab_template.ipynb`.
- Name: `team1/<initials>-<topic>.ipynb` or `team2/<initials>-<topic>.ipynb`. One owner per notebook.
- Outputs are stripped on commit (nbstripout hook). Never display staged footage in a committed notebook.
- Delete notebooks that are no longer used; the W&B run is the record of what happened.
