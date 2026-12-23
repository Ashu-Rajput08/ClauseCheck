import json
from unittest.mock import Mock
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient

from agents import Result
from backend import auth, main, monitoring


@pytest.fixture
def monitored(tmp_path, monkeypatch):
    workflow = Mock()
    workflow.retriever.ids = ["one"]
    workflow.retriever.index.count.return_value = 1
    monkeypatch.setattr(main, "Workflow", lambda: workflow)
    monkeypatch.setattr(monitoring, "LOG_DIR", tmp_path)
    with TestClient(main.app, base_url="https://localhost") as client:
        yield client, workflow, tmp_path / "api.jsonl"


def test_readiness_and_liveness(monitored, monkeypatch):
    client, workflow, log = monitored
    monkeypatch.setattr(monitoring, "database_ready", lambda: True)
    monkeypatch.setattr(monitoring, "models_ready", lambda: True)
    assert client.get("/ready").json()["status"] == "ready"
    workflow.retriever.index.count.return_value = 0
    monkeypatch.setattr(monitoring, "database_ready", Mock(side_effect=psycopg.Error("secret")))
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["checks"] == {"postgresql":False,"chromadb":False,"ollama":True}
    assert client.get("/health").status_code == 200
    assert "secret" not in log.read_text()


def test_private_metrics_and_logs(monitored, monkeypatch):
    client, workflow, log = monitored
    assert client.get("/metrics").status_code == 401
    monkeypatch.setitem(main.app.dependency_overrides, auth.owner, lambda:"tester")
    workflow.run.return_value = {"result":Result(answer="private-text", decision="ANSWER")}
    client.post("/chat",json={"question":"private-text"})
    workflow.run.side_effect = RuntimeError("private-text")
    response = client.post("/chat?unsafe=private-text",json={"question":"private-text"})
    assert response.status_code == 500 and "private-text" not in response.text
    request_id = response.headers["X-Request-ID"]
    chat = str(uuid4())
    monkeypatch.setattr(main.history, "turns", Mock(side_effect=psycopg.Error("private-text")))
    assert client.get("/chats/"+chat).status_code == 503
    stats = client.get("/metrics").json()
    assert stats["server_errors"] == 2 and stats["chat_samples"] == 1
    assert stats["chat_p95_ms"] >= 0 and stats["by_route"]["/chats/{chat_id}"] == 1
    raw = log.read_text()
    assert "private-text" not in raw and chat not in raw
    events = [json.loads(line) for line in raw.splitlines()]
    assert any(e.get("request_id")==request_id and e["error"]=="RuntimeError" for e in events)


def test_required_models(monkeypatch):
    response = Mock()
    monkeypatch.setattr(monitoring.httpx, "get", Mock(return_value=response))
    response.json.return_value = {"models":[{"name":monitoring.agents.MODEL}]}
    assert not monitoring.models_ready()
    response.json.return_value["models"].append({"name":monitoring.retrieval.MODEL})
    assert monitoring.models_ready()
