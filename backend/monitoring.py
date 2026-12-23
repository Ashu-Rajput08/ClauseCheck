"""Local, single-worker telemetry. Record only bounded labels and numeric data."""
import json
import logging
from collections import Counter, deque
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from math import ceil
from threading import Lock
from time import monotonic

import httpx

import agents
import retrieval
from backend import history, settings
from backend.local_db import LOCAL

LOG_DIR = LOCAL / "logs"


class Monitor:
    def __init__(self):
        self.lock = Lock()
        self.started = monotonic()
        self.statuses = Counter()
        self.routes = Counter()
        self.chat_ms = deque(maxlen=500)
        self.log = logging.Logger("clausecheck", logging.INFO)
        self.log.propagate = False
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(LOG_DIR / "api.jsonl", maxBytes=5_000_000,
                                          backupCount=4, encoding="utf-8")
        except OSError:
            handler = logging.StreamHandler()
        self.log.addHandler(handler)
        self.event("startup")

    def event(self, event, level=logging.INFO, **fields):
        self.log.log(level, json.dumps({
            "time": datetime.now(timezone.utc).isoformat(),
            "level": logging.getLevelName(level), "event": event, **fields
        }))

    def close(self):
        self.event("shutdown")
        for handler in list(self.log.handlers):
            self.log.removeHandler(handler)
            handler.close()

    def record(self, request, status, elapsed):
        route = getattr(request.scope.get("route"), "path", None) or "other"
        method = request.method if request.method in {"GET","POST","HEAD","OPTIONS"} else "other"
        with self.lock:
            self.statuses[status] += 1
            self.routes[route] += 1
            if route in ("/chat", "/chats/{chat_id}/messages") and status == 200:
                self.chat_ms.append(elapsed)
        level = logging.ERROR if status >= 500 else logging.WARNING if status >= 400 else logging.INFO
        self.event("request", level, request_id=request.state.request_id, method=method,
                   route=route, status=status, duration_ms=elapsed,
                   error=getattr(request.state, "error", None))

    def snapshot(self, busy):
        with self.lock:
            times = sorted(self.chat_ms)
            return {
                "uptime_seconds": int(monotonic()-self.started),
                "requests": sum(self.statuses.values()),
                "by_status": dict(self.statuses), "by_route": dict(self.routes),
                "server_errors": sum(n for status,n in self.statuses.items() if status >= 500),
                "chat_busy": busy, "chat_samples": len(times),
                "chat_p50_ms": times[ceil(len(times)*.5)-1] if times else None,
                "chat_p95_ms": times[ceil(len(times)*.95)-1] if times else None,
            }


def database_ready():
    with history.connect() as db:
        return db.execute("SELECT 1").fetchone() == (1,)


def models_ready():
    response = httpx.get(settings.OLLAMA + "/api/tags",
                         timeout=3, trust_env=False)
    response.raise_for_status()
    installed = {m["name"] for m in response.json()["models"]}
    return {agents.MODEL, retrieval.MODEL} <= installed


def readiness(workflow):
    def index_ready():
        store = workflow.retriever
        return store.index.count() == len(store.ids) > 0

    checks = {}
    for name, check in (("postgresql",database_ready), ("chromadb",index_ready),
                        ("ollama",models_ready)):
        try:
            checks[name] = bool(check())
        except Exception:
            # Each dependency can fail independently. Never expose connection details.
            checks[name] = False
    return checks
