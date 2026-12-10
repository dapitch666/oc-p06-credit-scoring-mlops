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
