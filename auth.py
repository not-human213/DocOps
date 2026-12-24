"""Local accounts and revocable, eight-hour bearer sessions."""

import base64
import hashlib
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from threading import BoundedSemaphore
from uuid import uuid4

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, SecretStr

DB_PATH = Path(__file__).with_name("users.sqlite3")
SESSION_SECONDS = 8 * 3600
router = APIRouter(prefix="/auth")
hasher = PasswordHasher()
# Bound concurrent Argon2 memory use even when many clients connect at once.
_hash_slots = BoundedSemaphore(2)
_dummy_hash = hasher.hash(secrets.token_bytes(32))


def initialize_db():
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash BLOB NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS sessions (
            token_hash BLOB PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(user_id),
            expires_at INTEGER NOT NULL
        )""")


class Credentials(BaseModel):
    username: str
    password: SecretStr


def authenticate(username: str, password: str) -> str:
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        row = db.execute(
            "SELECT user_id, password_hash FROM users WHERE username = ?",
            (username.strip().casefold(),),
        ).fetchone()
        stored = row[1] if row else _dummy_hash
        with _hash_slots:
            if isinstance(stored, bytes) and len(stored) == 32:
                # Only the original digest format is eligible for migration.
                valid = secrets.compare_digest(
                    stored, hashlib.sha256(password.encode()).digest()
                )
                if not valid:
                    # Keep failed logins expensive for legacy accounts as well.
                    hasher.hash(password)
                upgrade = True
            else:
                try:
                    valid = hasher.verify(stored, password)
                except (InvalidHashError, VerificationError):
                    valid = False
                upgrade = valid and hasher.check_needs_rehash(stored)
            if not row or not valid:
                raise HTTPException(401, "Incorrect username or password.")
            if upgrade:
                db.execute(
                    "UPDATE users SET password_hash = ? WHERE user_id = ? AND password_hash = ?",
                    (hasher.hash(password), row[0], stored),
                )
        return row[0]


def token_digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def issue_session(user_id: str, username: str, response: Response):
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        db.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (token_digest(token), user_id, now + SESSION_SECONDS),
        )
    response.headers["Cache-Control"] = "no-store"
    return {
        "username": username,
        "access_token": token,
        "token_type": "bearer",
        "expires_in": SESSION_SECONDS,
    }


@router.post("/register")
def register(data: Credentials, response: Response):
    username = data.username.strip().casefold()
    password = data.password.get_secret_value()
    if not 3 <= len(username) <= 80 or ":" in username or not username.isprintable():
        raise HTTPException(
            422, "Use 3–80 printable username characters without a colon."
        )
    if not 12 <= len(password) <= 200 or not password.strip():
        raise HTTPException(422, "Use a password of 12–200 characters.")
    user_id = str(uuid4())
    with _hash_slots:
        digest = hasher.hash(password)
    try:
        with closing(sqlite3.connect(DB_PATH)) as db, db:
            db.execute(
                "INSERT INTO users (user_id, username, password_hash) VALUES (?, ?, ?)",
                (user_id, username, digest),
            )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "That username is already registered.") from exc
    return issue_session(user_id, username, response)


@router.post("/login")
def login(data: Credentials, response: Response):
    username = data.username.strip().casefold()
    user_id = authenticate(username, data.password.get_secret_value())
    return issue_session(user_id, username, response)


def current_user(request: Request) -> str:
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "basic":
        try:
            decoded = base64.b64decode(value, validate=True).decode("utf-8")
            username, password = decoded.split(":", 1)
        except ValueError as exc:
            raise HTTPException(401, "Invalid credentials.") from exc
        return authenticate(username, password)
    if scheme.lower() == "bearer" and value:
        with closing(sqlite3.connect(DB_PATH)) as db:
            row = db.execute(
                """SELECT users.user_id FROM sessions JOIN users USING (user_id)
                   WHERE token_hash = ? AND expires_at > ?""",
                (token_digest(value), int(time.time())),
            ).fetchone()
        if row:
            return row[0]
    raise HTTPException(
        401, "Sign in to continue.", headers={"WWW-Authenticate": "Bearer"}
    )


@router.post("/logout", status_code=204)
def logout(request: Request):
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not value:
        raise HTTPException(401, "A session token is required.")
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.execute("DELETE FROM sessions WHERE token_hash = ?", (token_digest(value),))
