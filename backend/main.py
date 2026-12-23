"""Local HTTP interface for ClauseCheck."""
import logging
from contextlib import asynccontextmanager
from threading import Lock
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from typing import Literal

import httpx
from uuid import UUID, uuid4
from time import monotonic
from ollama import ResponseError
import psycopg
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.exceptions import RequestValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from backend import history, auth, monitoring
from backend.answers import PolicyAnswers
from pydantic import BaseModel, ConfigDict, Field

from agents import Result
from workflow import Workflow


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1200,
                          examples=["How long do I have to accept my offer?"])


class Health(BaseModel):
    status: Literal["ok"] = "ok"


@asynccontextmanager
async def lifespan(app: FastAPI):
    monitor = app.state.monitor = monitoring.Monitor()
    try:
        app.state.workflow = Workflow()
        app.state.answers = PolicyAnswers()
        app.state.busy = Lock()
        try:
            yield
        finally:
            app.state.workflow.close()
    except Exception as exc:
        monitor.event("lifecycle_failure", logging.ERROR, error=type(exc).__name__)
        raise
    finally:
        monitor.close()


app = FastAPI(title="ClauseCheck API", version="1.0.0", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.include_router(auth.router)


@app.middleware("http")
async def protect(request: Request, call_next):
    started = monotonic()
    request.state.request_id = uuid4().hex
    try:
        response = await dispatch(request, call_next)
    except Exception as exc:
        request.state.error = type(exc).__name__
        response = JSONResponse({"detail":"Unexpected server error. Please try again."}, status_code=500)
    response.headers["X-Request-ID"] = request.state.request_id
    app.state.monitor.record(request, response.status_code, round((monotonic()-started)*1000, 1))
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = "frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
    return response


async def dispatch(request, call_next):
    origin = request.headers.get("origin")
    if request.method not in {"GET", "HEAD"}:
        expected = str(request.base_url).rstrip("/")
        if origin and origin != expected:
            return JSONResponse({"detail":"Invalid origin."}, status_code=403)
        if request.headers.get("content-type","").split(";")[0].lower() != "application/json":
            return JSONResponse({"detail":"JSON required."}, status_code=415)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_error(request, error):
    # FastAPI's default validation response can echo credentials.
    return JSONResponse({"detail":"Invalid request. Check your input."}, status_code=422)


@app.get("/health")
def health() -> Health:
    """Check API liveness without running inference."""
    return Health()


@app.get("/ready")
def ready(request: Request):
    checks = monitoring.readiness(app.state.workflow)
    ok = all(checks.values())
    if not ok:
        request.state.error = "unavailable:" + ",".join(k for k,v in checks.items() if not v)
    return JSONResponse({"status":"ready" if ok else "degraded", "checks":checks},
                        status_code=200 if ok else 503)


@app.get("/metrics")
def metrics(key: str = Depends(auth.owner)):
    return app.state.monitor.snapshot(app.state.busy.locked())


@app.post("/chat", responses={
    503: {"description": "Workflow busy or model unavailable"},
    504: {"description": "Model timed out"},
})
def chat(body: ChatRequest, key: str = Depends(auth.owner)) -> Result:
    """Ask one employee policy question and return the decision, answer and citations."""
    return run_question(body.question, key)


class Message(ChatRequest):
    id: UUID


@app.exception_handler(psycopg.Error)
@app.exception_handler(FileNotFoundError)
async def database_failure(request, error):
    request.state.error = type(error).__name__
    return JSONResponse({"detail": "Chat storage unavailable."}, status_code=503)


@app.exception_handler(httpx.RequestError)
@app.exception_handler(ConnectionError)
@app.exception_handler(ResponseError)
@app.exception_handler(TimeoutError)
async def model_failure(request, error):
    request.state.error = type(error).__name__
    if isinstance(error, (httpx.TimeoutException, TimeoutError)):
        return JSONResponse({"detail":"Model timed out. Please retry."}, status_code=504)
    return JSONResponse({"detail":"Model unavailable. Check Ollama and retry."}, status_code=503)


@app.get("/chats")
def chats(key: str = Depends(auth.owner)):
    return history.summaries(key)


@app.get("/chats/{chat_id}")
def messages(chat_id: UUID, key: str = Depends(auth.owner)):
    return history.turns(key, chat_id)


@app.post("/chats/{chat_id}/messages")
def message(chat_id: UUID, body: Message, key: str = Depends(auth.owner)):
    return run_question(body.question, key, (key, chat_id, body.id))


def run_question(question, owner, identity=None):
    if not app.state.busy.acquire(blocking=False):
        raise HTTPException(503, "Workflow busy. Try again shortly.")
    try:
        # ask() converts service failures to policy abstentions. Keep them distinct here.
        resolved = question
        if identity:
            key, chat_id, request_id = identity
            cached = history.replay(*identity, question)
            if cached:
                return cached
            previous = history.turns(key, chat_id, limit=4)
            resolved = history.resolve(app.state.workflow.reader, previous, question)
        result = app.state.answers.lookup(app.state.workflow, owner, resolved)
        if identity:
            return history.save(*identity, question, resolved, result)
        return result
    finally:
        app.state.busy.release()


ui = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if (ui / "index.html").is_file():
    app.mount("/", StaticFiles(directory=ui, html=True), name="frontend")
