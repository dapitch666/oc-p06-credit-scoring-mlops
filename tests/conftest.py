import pytest


@pytest.fixture
def uri(tmp_path, monkeypatch):
    """A temporary tracking URI. The working folder moves too, so artifacts stay in tmp_path."""
    monkeypatch.chdir(tmp_path)
    return f"sqlite:///{tmp_path / 'mlflow.db'}"
