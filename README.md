# Credit scoring MLOps

Credit scoring model with a business-cost decision threshold, tracked and registered with MLflow.

## Goal

Prêt à dépenser, a fictional consumer credit company, wants a model that predicts the probability
that a client defaults on a loan. The model is trained on the Home Credit Default Risk dataset.

Errors are not equal. The business cost counts a defaulting client we accept (false negative) as 10
times a good client we refuse (false positive). The decision threshold is the one that minimizes
this cost on out-of-fold predictions. AUC and accuracy are logged next to the cost.

The project is part of the OpenClassrooms AI Engineer training program. It covers experiment
tracking, the MLflow UI, the model registry and a local serving test. It has no API, no database
and no deployment.

## Setup

Download the Home Credit Default Risk files and unzip them into `data/raw/`. The folder is
git-ignored. To store the data elsewhere, set `DATA_DIR` to a folder that contains `raw/`.
Processed files are written to `processed/` in the same root.

Install the dependencies:

```bash
uv sync
```

## MLflow server

Port 5000 is taken by AirPlay on macOS, so the server uses 5001:

```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

The UI is at http://127.0.0.1:5001. Notebooks and scripts read the tracking URI from
`MLFLOW_TRACKING_URI`, which defaults to `http://127.0.0.1:5001`:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
```

All runs go to one experiment, `credit-scoring`. A `stage` tag separates the steps: `reference`,
`baseline`, `features`, `selection`, `comparison`, `tuning` and `final`. The training script sets
`reference`, `baseline` and `comparison` by default and takes any other value from `--stage`. The
tuning script sets `tuning` and the final script sets `final`.

## Training and tuning

Notebooks 01 and 02 build the version 1 (v1) feature tables. The version 2 (v2) tables are built
from them with `build_v2`, which needs the cached v1 tables. It has no command-line entry point:

```bash
uv run python -c "from oc_p06_credit_scoring_mlops.build_v2 import build_v2; build_v2()"
```

Run the steps in this order. The first command logs the two references and the four first models
(six runs, about 27 minutes, about 4 GB of memory at peak):

```bash
uv run python -m oc_p06_credit_scoring_mlops.train references baselines
```

Train LightGBM and the logistic regression on all features of v1 and v2, with the stage `features`.
These full runs come first, because `--top-n` reads its ranking from the latest clean full
LightGBM run of the feature set, whatever its stage:

```bash
uv run python -m oc_p06_credit_scoring_mlops.train lightgbm --features v1 --stage features
uv run python -m oc_p06_credit_scoring_mlops.train lightgbm --features v2 --stage features
uv run python -m oc_p06_credit_scoring_mlops.train logreg-C0.1 --features v2 --stage features
```

Train LightGBM on the top N features, with the stage `selection`: 50, 100, 150, 200 and 300 for v2,
100 and 200 for v1:

```bash
for n in 50 100 150 200 300; do
  uv run python -m oc_p06_credit_scoring_mlops.train lightgbm --features v2 --top-n $n --stage selection
done
for n in 100 200; do
  uv run python -m oc_p06_credit_scoring_mlops.train lightgbm --features v1 --top-n $n --stage selection
done
```

Train the six models of the comparison on the top 200 of v2:

```bash
uv run python -m oc_p06_credit_scoring_mlops.train comparison --features v2 --top-n 200 --stage comparison
```

Search the LightGBM parameters with Optuna on the top 200 of v2. Each trial is a nested run without
a model artifact. These are the values used, which are also the defaults.

```bash
uv run python -m oc_p06_credit_scoring_mlops.tuning --n-trials 60 --timeout 6000
```

The study is stored in a SQLite file, so a rerun of the same command resumes it. `--n-trials` is
the total, and the rerun only runs the missing trials. A study does not resume at another commit.

Fit the final model on all development rows with the adopted parameters, score the holdout set
and register the model. The script reads the parameters from the `adopted_params` tag of the
tuning run. Check the plan first with a dry run, which logs nothing, then run it:

```bash
uv run python -m oc_p06_credit_scoring_mlops.final --dry-run
uv run python -m oc_p06_credit_scoring_mlops.final
```

The holdout set is scored once. A guard refuses a second score for the same configuration and
prints the commit of the earlier run. The `--force-holdout` flag overrides it. The guard reads the
run records in MLflow, so never delete the final run and never purge the database. With
`--sample N`, the script skips the holdout and the registration.

The training and tuning scripts accept `--sample N`, which runs on a stratified sample and adds
`-sample` to the run names. All three accept `--dry-run`, which prints the plan without reading
data or logging. Run a script with `--help` to see all options. To follow a long run, send the
output to a log file and read it:

```bash
nohup uv run python -m oc_p06_credit_scoring_mlops.tuning > logs/tuning.log 2>&1 &
tail -f logs/tuning.log
```

### Clean-tree rule

Every run records the git commit and a `git_dirty` flag as tags. Commit before any run on the full
data. The training script only warns on a dirty tree, and the tuning and final scripts refuse to
start. The
notebooks stop when a run they read was not made from a clean tree, so such a run never feeds a
decision.

## Notebooks

Run the notebooks in order. Notebooks 03 and 04 train nothing: they read the runs from MLflow, so
run the scripts first. To run one from the command line:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

1. `01_eda.ipynb`: exploratory analysis of the application table and the six secondary tables.
2. `02_feature_engineering.ipynb`: builds the v1 features. It needs about 6 GB of free memory.
3. `03_baselines.ipynb`: compares two references and four first models, and plots the cost against
   the threshold.
4. `04_features_and_models.ipynb`: compares v2 with v1, selects the top features and compares six
   models.

## Project layout

```text
.
├── notebooks/                          the four notebooks above
├── src/oc_p06_credit_scoring_mlops/
│   ├── config.py                       paths, seed, tracking URI
│   ├── data.py                         memory-conscious reading of the raw tables
│   ├── features.py, build.py           v1 features and their Parquet cache
│   ├── features_v2.py, build_v2.py     v2 features and their Parquet cache
│   ├── split.py                        fixed stratified holdout split
│   ├── preprocessing.py                pipeline fitted inside each fold
│   ├── models.py                       boosted classifiers with early stopping
│   ├── baselines.py                    dummy and business-rule references
│   ├── cost.py, threshold.py           business cost and threshold search
│   ├── evaluation.py                   cross-validation with out-of-fold predictions
│   ├── tracking.py                     MLflow logging of one model
│   ├── comparison.py                   helpers for the comparison notebook
│   ├── train.py                        training script
│   ├── tuning.py                       Optuna search
│   ├── final.py                        final model, holdout score, registration
│   └── scoring_model.py                serving wrapper that returns probability and decision
├── tests/                              one test file per module
├── pyproject.toml, uv.lock             dependencies
├── .pre-commit-config.yaml, .gitattributes
└── README.md
```

## Main decisions

- Feature set: v2. It lowers the cost of LightGBM and of the logistic regression, at the price of
  about 2 GB more peak memory (notebook 04).
- Feature selection: the top 200 features of v2 by LightGBM gain. They cannot be told apart from
  all 588 on cost and AUC, with a third of the columns and about a third of the fit time
  (notebook 04).
- Model: LightGBM. CatBoost and XGBoost tie with it on cost, and CatBoost takes about eight times
  longer, which would cut the number of tuning trials (notebook 04).
- No class weights. They move the best threshold from about 0.08 to about 0.5 and do not lower the
  cost (notebook 03).
- Threshold tuned on the business cost, on out-of-fold predictions. The default of 0.5 costs nearly
  as much as accepting everyone (notebook 03).
- Everything fitted on data lives in a pipeline fitted within each fold. One constant fixes every
  random seed. The holdout set is used once, on the final model.

## Results

### Tuning

The search ran 55 trials, 27 complete and 28 pruned. The timeout stopped it before the 60 planned.
Trial 32 was adopted. On the confirmation folds, a second split of the development rows with seed
43, it lowered the cost by 0.0031 (standard error 0.0013) and raised the AUC by 0.0014 (standard
error 0.00044) against the reference parameters. The AUC gap, the train AUC minus the validation
AUC, does not improve on these folds: 0.112 for trial 32 against 0.113 for the reference. The lower
gap seen during the search, 0.096 against 0.109, comes from the selection folds, the ones that
ranked the trials. Trial 32 was picked there, so that reduction does not hold on independent folds.

### Final model

The final LightGBM was fitted on all development rows with the parameters of trial 32. The
decision threshold is 0.086. It was chosen on the out-of-fold predictions of a refit on the five
folds. The cross-fitted cost of that refit is 0.480 and the holdout cost is 0.475. The refit uses
the folds that selected trial 32, so its cost is the less reliable of the two cross-validated
figures. The confirmation folds give 0.483. On the holdout set, the AUC is 0.794, the accuracy 75%,
the recall 69% and the precision 20%. In business terms, the model catches about seven defaulting
clients in ten, and about one refused client in five is a real default. This is the price of
counting a false negative 10 times a false positive.

The model is registered as `credit-scoring`, version 1, with the alias `champion`. The registered
model returns the probability of default and the decision, 1 meaning refuse, with the threshold
built in. The threshold is also a tag on the version.

### To come

TODO: SHAP explanations, global and for one client.

TODO: local serving test of the registered model.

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
