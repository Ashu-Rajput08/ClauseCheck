import os
from uuid import uuid4
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from backend import main, history
from agents import Result


def test_no_invented_amount():
    reader = Mock()
    reader.with_structured_output.return_value.invoke.return_value = history.Rewrite(
        follow_up=True, standalone_question="Can I request 9000?")
    previous = [dict(question="Travel?", resolved="Travel?", result={"answer":"9000"})]
    assert history.resolve(reader, previous, "Can I request it?") == "Can I request it?"


def test_failed_retries_do_not_replace_context():
    reader = Mock()
    invoke = reader.with_structured_output.return_value.invoke
    invoke.return_value = history.Rewrite(follow_up=True, standalone_question="Extend offer deadline?")
    previous = [dict(question="Offer deadline?", resolved="Offer deadline?",
                     result={"decision":"ANSWER", "answer":"7 days"})]
    previous.extend(dict(question="More time?", resolved="More time?",
                         result={"decision":status, "answer":"No evidence"})
                    for status in ("OUT_OF_SCOPE", "INSUFFICIENT_EVIDENCE"))
    assert history.resolve(reader, previous, "Can I extend it?") == "Extend offer deadline?"
    assert "No evidence" not in str(invoke.call_args)


@pytest.mark.skipif(not os.getenv("CC_TEST_DB"), reason="requires local PostgreSQL")
def test_persistent_conversations(monkeypatch):
    workflow = Mock()
    monkeypatch.setattr(main, "Workflow", lambda: workflow)
    workflow.run.return_value = {"result": Result(decision="ANSWER", answer="7 days",
        citations=[dict(policy_id="HR", clause="2.1", page=6, text="7 days")])}
    rewrite = workflow.reader.with_structured_output.return_value.invoke
    rewrite.return_value = history.Rewrite(follow_up=True, standalone_question="Extend offer deadline?")
    key = uuid4()
    monkeypatch.setitem(main.app.dependency_overrides, main.auth.owner, lambda: str(key))
    path = "/chats/" + str(uuid4())
    body = {"id": str(uuid4()), "question":"Offer deadline?"}
    try:
        with TestClient(main.app, base_url="https://localhost") as client:
            first = client.post(path+"/messages", json=body)
            assert first.status_code == 200
            assert client.post(path+"/messages", json=body).json() == first.json()
            assert workflow.run.call_count == 1
        with TestClient(main.app, base_url="https://localhost") as client:
            assert client.get("/chats").json()[0]["title"] == body["question"]
            assert client.get(path).json()[0]["result"]["citations"][0]["page"] == 6
            assert client.get(path, headers={"X-Chat-Key":str(uuid4())}).json()[0]["id"] == body["id"]
            assert client.post(path+"/messages", json={"id":str(uuid4()),"question":"Extend it?"}).is_success
            workflow.run.assert_called_with("Extend offer deadline?")
            assert len(client.get(path).json()) == 2
            assert client.post("/chats/"+str(uuid4())+"/messages", json=body).is_success
            assert rewrite.call_count == 1
    finally:
        with history.connect() as db:
            db.execute("DELETE FROM clausecheck_turns WHERE owner=%s", (str(key),))
