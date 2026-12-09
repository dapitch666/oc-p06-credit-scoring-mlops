from pathlib import Path

import pytest

from oc_p06_credit_scoring_mlops import config


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(config.DATA_DIR_ENV, raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


def test_default_paths_are_under_project_data() -> None:
    assert config.raw_dir() == config.PROJECT_ROOT / "data" / "raw"
    assert config.processed_dir() == config.PROJECT_ROOT / "data" / "processed"


def test_data_dir_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(config.DATA_DIR_ENV, str(tmp_path))
    assert config.raw_dir() == tmp_path / "raw"
    assert config.processed_dir() == tmp_path / "processed"


def test_tracking_uri_default() -> None:
    assert config.tracking_uri() == "http://127.0.0.1:5001"


def test_tracking_uri_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:9999")
    assert config.tracking_uri() == "http://localhost:9999"


def test_project_root_holds_pyproject() -> None:
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()
