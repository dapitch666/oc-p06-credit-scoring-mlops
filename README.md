# Credit scoring MLOps

Credit scoring model with a business-cost decision threshold, tracked and registered with MLflow.

## Context

This project is part of the OpenClassrooms AI Engineer training program.

Prêt à dépenser, a fictional consumer credit company, wants a scoring model that predicts the
probability that a client defaults on a loan. The model is trained on the Home Credit Default Risk
dataset. The project covers the experiment tracking, the model registry and a local serving test
with MLflow.

## Quick start

Download the Home Credit Default Risk files and unzip them into `data/raw/`. The folder is
git-ignored. To store the data elsewhere, set `DATA_DIR` to a folder that contains `raw/`.

Install the dependencies:

```bash
uv sync
```

Start the MLflow server. Port 5000 is taken by AirPlay on macOS, so the server uses 5001:

```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

The UI is at http://127.0.0.1:5001. Notebooks and scripts read the tracking URI from
`MLFLOW_TRACKING_URI`, which defaults to `http://127.0.0.1:5001`:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
```

Run the notebooks in order. To run the exploratory data analysis from the command line:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

To build the features, run the second notebook. It needs about 6 GB of free memory and writes the
train and test tables to `data/processed/`:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_feature_engineering.ipynb
```

## Development setup

To work on the code after cloning, install the ruff hooks (lint and format, notebooks included) and
the nbstripout git filter:

```bash
uv run pre-commit install

uv run nbstripout --install --attributes .gitattributes
NB="$(pwd)/.venv/bin/python -m nbstripout --keep-output --keep-count"
git config filter.nbstripout.clean "$NB"
git config diff.ipynb.textconv "$NB -t"
git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info.version"
```

The filter strips the metadata that the editor rewrites (kernel, Python version) from the committed
notebooks and from the diffs. It keeps the outputs and the execution counts, because the notebooks
are deliverables.

- `.gitattributes` is versioned and applies the filter to every notebook. The filter itself lives
  in `.git/config`, which is not versioned: run these commands once after cloning.
- `nbstripout --install` does not record any option, hence the `git config` lines. Run them again
  after any new `--install`.
- `git status` may still list a notebook that the editor only re-saved. Its `git diff` is empty,
  and `git add` clears it.
- VS Code compares notebooks without the filter, so its diff view still shows the metadata
  changes. To hide them, add `"notebook.diff.ignoreMetadata": true` to the VS Code
  `settings.json`.

To run the hooks on every file without committing:

```bash
uv run pre-commit run --all-files
```
