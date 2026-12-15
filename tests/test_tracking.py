import mlflow
import numpy as np
import pandas as pd
import pytest

from oc_p06_credit_scoring_mlops.tracking import EXPERIMENT, REQUIRED_TAGS, log_run

TAGS = dict.fromkeys(REQUIRED_TAGS, "x")
METRICS = {"business_cost": 0.5, "best_threshold": 0.4, "roc_auc": 0.7, "leak_suspected": False}


@pytest.fixture
def uri(tmp_path):
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


def test_log_run(uri):
    y = pd.Series([0, 1, 0, 1, 0, 0])
    proba = np.array([0.1, 0.8, 0.3, 0.45, 0.2, 0.5])
    run_id = log_run("demo", "A demo run.", TAGS, {"strategy": "prior"}, METRICS, y, proba, 7, uri)
    client = mlflow.MlflowClient(uri)
    run = client.get_run(run_id)
    assert client.get_experiment_by_name(EXPERIMENT) is not None
    assert run.info.run_name == "demo"
    assert run.data.metrics["business_cost"] == 0.5
    assert run.data.params["strategy"] == "prior"
    assert run.data.params["n_features"] == "7"
    assert run.data.tags["stage"] == "x"
    assert run.data.tags["mlflow.note.content"] == "A demo run."
    assert run.data.tags["leak_suspected"] == "false"
    artifacts = {item.path for item in client.list_artifacts(run_id)}
    assert artifacts == {"roc_curve_oof.png", "confusion_matrix_oof.png"}


def test_missing_tag(uri):
    tags = {key: value for key, value in TAGS.items() if key != "stage"}
    with pytest.raises(ValueError, match="stage"):
        log_run("demo", "d", tags, {}, METRICS, pd.Series([0, 1]), np.array([0.1, 0.9]), 1, uri)
