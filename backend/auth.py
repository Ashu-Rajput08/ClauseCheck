"""Local accounts and revocable PostgreSQL sessions."""
import hashlib
import secrets
import time
from collections import deque
from threading import BoundedSemaphore, Lock
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from backend import history

router = APIRouter(prefix="/auth")
COOKIE = "__Host-clausecheck"
TTL = 12 * 3600
attempts = deque()
lock = Lock()
slots = BoundedSemaphore(2)


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(pattern=r"^[a-zA-Z0-9_.-]{3,32}$")
    password: SecretStr = Field(min_length=12, max_length=128)


class Registration(Credentials):
    legacy_key: UUID | None = None


def throttle():
    # Single-worker local service. Bound both request frequency and scrypt memory.
    with lock:
        now = time.monotonic()
        while attempts and attempts[0] <= now - 60:
            attempts.popleft()
        if len(attempts) >= 12:
            raise HTTPException(429, "Too many attempts. Try again in a minute.")
        attempts.append(now)


def derive(password, salt):
    if not slots.acquire(blocking=False):
        raise HTTPException(429, "Please try again shortly.")
    try:
        return hashlib.scrypt(password.get_secret_value().encode(), salt=salt,
                              n=32768, r=8, p=3, maxmem=64*1024*1024)
    finally:
        slots.release()


def digest(token):
    return hashlib.sha256(token.encode()).digest()


def issue(db, request, response, user_id, username):
    token = secrets.token_urlsafe(32)
    db.execute("DELETE FROM cc_sessions WHERE expires <= now() OR token_hash=%s",
               (digest(request.cookies.get(COOKIE, "")),))
    db.execute("""INSERT INTO cc_sessions(token_hash, account, expires)
                  VALUES (%s,%s,now()+make_interval(secs => %s))""",
               (digest(token), user_id, TTL))
    response.set_cookie(COOKIE, token, max_age=TTL, secure=True, httponly=True, samesite="strict")
    return {"username": username}


@router.post("/register", status_code=201)
def register(body: Registration, request: Request, response: Response):
    throttle()
    history.initialize()
    name = body.username.lower()
    salt = secrets.token_bytes(16)
    password_hash = derive(body.password, salt)
    user_id = uuid4()
    with history.connect() as db:
        created = db.execute("""INSERT INTO cc_users(id, username, salt, password_hash)
            VALUES (%s,%s,%s,%s) ON CONFLICT(username) DO NOTHING RETURNING id""",
            (user_id, name, salt, password_hash)).fetchone()
        if not created:
            raise HTTPException(409, "Could not create account. Try another username.")
        if body.legacy_key:
            db.execute("UPDATE clausecheck_turns SET owner=%s WHERE owner=%s",
                       (str(user_id), hashlib.sha256(body.legacy_key.bytes).hexdigest()))
        return issue(db, request, response, user_id, name)


@router.post("/login")
def login(body: Credentials, request: Request, response: Response):
    throttle()
    history.initialize()
    name = body.username.lower()
    with history.connect() as db:
        row = db.execute("SELECT id,salt,password_hash FROM cc_users WHERE username=%s",
                         (name,)).fetchone()
    candidate = derive(body.password, row[1] if row else bytes(16))
    if not row or not secrets.compare_digest(candidate, row[2]):
        raise HTTPException(401, "Incorrect username or password.")
    with history.connect() as db:
        return issue(db, request, response, row[0], name)


def account(request: Request):
    token = request.cookies.get(COOKIE)
    if token:
        history.initialize()
        with history.connect() as db:
            row = db.execute("""SELECT u.id,u.username FROM cc_sessions s JOIN cc_users u
                ON u.id=s.account WHERE token_hash=%s AND expires>now()""", (digest(token),)).fetchone()
            if row:
                return row
    raise HTTPException(401, "Sign in to continue.")


def owner(request: Request, user=Depends(account)):
    if request.headers.get("X-Account", user[1]) != user[1]:
        raise HTTPException(401, "Account changed. Reload to continue.")
    return str(user[0])


@router.get("/me")
def me(user=Depends(account)):
    return {"username": user[1]}


@router.post("/logout")
def logout(request: Request, response: Response):
    history.initialize()
    with history.connect() as db:
        db.execute("DELETE FROM cc_sessions WHERE token_hash=%s",
                   (digest(request.cookies.get(COOKIE, "")),))
    response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict")
    return {"ok": True}
