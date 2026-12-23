import pytest

from backend import monitoring


@pytest.fixture(autouse=True)
def temporary_logs(monkeypatch, tmp_path):
    monkeypatch.setattr(monitoring, "LOG_DIR", tmp_path)
