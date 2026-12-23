import hashlib
import os
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from backend import main, auth, history


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "Workflow", Mock())
    auth.attempts.clear()
    with TestClient(main.app, base_url="https://localhost") as client:
        yield client
    auth.attempts.clear()


def test_requires_login(client):
    assert client.get("/chats", headers={"X-Chat-Key":str(uuid4())}).status_code == 401
    assert client.post("/chat", json={"question":"hello"}).status_code == 401
    assert client.get("/auth/me").status_code == 401


def test_request_protection(client):
    assert client.post("/auth/logout", json={}, headers={"Origin":"https://example.org"}).status_code == 403
    assert client.post("/auth/login", data={"username":"test"}).status_code == 415
    error = client.post("/auth/register", json={"username":"test","password":"shortsecret"})
    assert error.status_code == 422 and "shortsecret" not in error.text
    for _ in range(12):
        auth.throttle()
    assert client.post("/auth/login",json={"username":"test","password":uuid4().hex}).status_code == 429


@pytest.mark.skipif(not os.getenv("CC_TEST_DB"), reason="requires PostgreSQL")
def test_accounts(client):
    a,b = [dict(username=uuid4().hex, password=uuid4().hex) for _ in range(2)]
    legacy = uuid4()
    old = hashlib.sha256(legacy.bytes).hexdigest()
    history.initialize()
    try:
        chat = uuid4()
        history.save(old, chat, uuid4(), "Private", "Private", main.Result(decision="ANSWER",answer="test"))
        r = client.post("/auth/register", json={**a,"legacy_key":str(legacy)})
        assert r.status_code == 201
        assert all(flag in r.headers["set-cookie"] for flag in ("HttpOnly","Secure","SameSite=strict"))
        assert client.get("/chats").json()[0]["title"] == "Private"
        token = client.cookies.get(auth.COOKIE)
        assert client.post("/auth/logout",json={}).is_success
        assert client.get("/chats",headers={"Cookie":f"{auth.COOKIE}={token}"}).status_code == 401
        assert client.post("/auth/register",json={**b,"legacy_key":str(legacy)}).is_success
        assert client.get(f"/chats/{chat}").json() == []
        assert client.get("/chats",headers={"X-Account":a["username"]}).status_code == 401
        assert client.post("/auth/login",json={**a,"password":b["password"]}).status_code == 401
        assert client.post("/auth/login",json=a).is_success
        assert client.get("/auth/me").json() == {"username":a["username"]}
        assert client.get("/chats").json()[0]["title"] == "Private"
        with history.connect() as db:
            db.execute("UPDATE cc_sessions SET expires=now() WHERE token_hash=%s",
                       (auth.digest(client.cookies.get(auth.COOKIE)),))
        assert client.get("/chats").status_code == 401
    finally:
        with history.connect() as db:
            ids = db.execute("DELETE FROM cc_users WHERE username IN (%s,%s) RETURNING id",
                             (a["username"],b["username"])).fetchall()
            db.execute("DELETE FROM clausecheck_turns WHERE owner=ANY(%s)", ([old]+[str(i[0]) for i in ids],))
