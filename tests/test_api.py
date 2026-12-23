from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from agents import Result
from backend import main


@pytest.fixture
def api(monkeypatch):
    workflow = Mock()
    monkeypatch.setattr(main, "Workflow", lambda: workflow)
    monkeypatch.setitem(main.app.dependency_overrides, main.auth.owner, lambda: "test-user")
    with TestClient(main.app, base_url="https://localhost") as client:
        yield client, workflow
    workflow.close.assert_called_once_with()


def test_health_and_docs(api):
    client, workflow = api
    assert client.get("/health").json() == {"status": "ok"}
    assert "SwaggerUIBundle" in client.get("/docs").text
    assert "/chat" in client.get("/openapi.json").json()["paths"]
    workflow.run.assert_not_called()


def test_chat(api):
    client, workflow = api
    result = Result(decision="ANSWER", answer="Seven days.", citations=[
        dict(policy_id="HR", clause="2.1", page=6, text="Seven days.")
    ])
    workflow.run.return_value = {"result": result, "document": "private"}
    response = client.post("/chat", json={"question": "  Offer deadline? "})
    assert response.json() == result.model_dump()
    workflow.run.assert_called_once_with("Offer deadline?")


@pytest.mark.parametrize("body", [{}, {"question": " "}, {"question": "a" * 1201},
                                  {"question": "test", "plan": "policy"}])
def test_invalid_requests(api, body):
    client, workflow = api
    assert client.post("/chat", json=body).status_code == 422
    workflow.run.assert_not_called()


@pytest.mark.parametrize("error,status", [(ConnectionError, 503), (httpx.ReadTimeout, 504),
                                          (RuntimeError, 500)])
def test_errors(api, error, status):
    client, workflow = api
    workflow.run.side_effect = error("private")
    response = client.post("/chat", json={"question": "Offer deadline?"})
    assert response.status_code == status
    assert "private" not in response.text
    assert not main.app.state.busy.locked()


def test_busy(api):
    client, workflow = api
    with main.app.state.busy:
        assert client.post("/chat", json={"question": "Offer deadline?"}).status_code == 503
        assert client.get("/health").status_code == 200
    workflow.run.assert_not_called()
