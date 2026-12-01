"""Локальная аутентификация для прототипа.

Пароли никогда не хранятся в открытом виде: используется PBKDF2-HMAC-SHA256
с индивидуальной солью. Сессии хранятся в SQLite и выдаются через HttpOnly-cookie.
Для production SQLite можно заменить на PostgreSQL/Redis без изменения API.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import HTTPException, Request, Response
from pydantic import BaseModel, Field, field_validator

from backend.phone import normalize_phone

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "talk2bank.sqlite3"
SESSION_COOKIE = "talk2bank_session"
SESSION_TTL = timedelta(days=14)
PBKDF2_ITERATIONS = 310_000
USERNAME_RE = re.compile(r"^[a-zA-Zа-яА-ЯёЁ0-9_.-]{3,32}$")


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    username: str = Field(min_length=3, max_length=32)
    phone: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=128)
    password_confirmation: str = Field(min_length=8, max_length=128)

    @field_validator("username")
    @classmethod
    def valid_username(cls, value: str) -> str:
        value = value.strip()
        if not USERNAME_RE.fullmatch(value):
            raise ValueError("Имя пользователя: 3–32 символа, только буквы, цифры, ., _ и -")
        return value

    @field_validator("phone")
    @classmethod
    def valid_phone(cls, value: str) -> str:
        try:
            return normalize_phone(value)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("email")
    @classmethod
    def valid_email(cls, value: str) -> str:
        value = value.strip().lower()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            raise ValueError("Введите корректный адрес электронной почты")
        return value

    @field_validator("password_confirmation")
    @classmethod
    def valid_confirmation(cls, value: str) -> str:
        return value


class UpdatePhoneRequest(BaseModel):
    phone: str = Field(min_length=3, max_length=32)

    @field_validator("phone")
    @classmethod
    def valid_phone(cls, value: str) -> str:
        try:
            return normalize_phone(value)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc


class LoginRequest(BaseModel):
    identifier: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class AuthStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL UNIQUE,
                    username TEXT NOT NULL UNIQUE,
                    phone TEXT NOT NULL DEFAULT '',
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS sessions_expiry_idx ON sessions(expires_at);
                CREATE TABLE IF NOT EXISTS chat_history (
                    user_id INTEGER NOT NULL,
                    session_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY(user_id, session_id, position)
                );
                """
            )
            # Миграция для баз, созданных до появления SMS-подтверждения.
            columns = {row["name"] for row in db.execute("PRAGMA table_info(users)")}
            if "phone" not in columns:
                db.execute("ALTER TABLE users ADD COLUMN phone TEXT NOT NULL DEFAULT ''")

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _hash_password(password: str, salt: bytes | None = None) -> str:
        salt = salt or secrets.token_bytes(16)
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
        return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"

    @staticmethod
    def _verify_password(password: str, encoded: str) -> bool:
        try:
            algorithm, iterations, salt_hex, digest_hex = encoded.split("$", 3)
            if algorithm != "pbkdf2_sha256":
                return False
            actual = hashlib.pbkdf2_hmac(
                "sha256", password.encode(), bytes.fromhex(salt_hex), int(iterations)
            )
            return hmac.compare_digest(actual.hex(), digest_hex)
        except (ValueError, TypeError):
            return False

    @staticmethod
    def public_user(row: sqlite3.Row | dict) -> dict:
        return {
            "id": row["id"],
            "email": row["email"],
            "username": row["username"],
            "phone": row["phone"] or "",
            "created_at": row["created_at"],
        }

    def register(self, request: RegisterRequest) -> dict:
        if request.password != request.password_confirmation:
            raise HTTPException(422, "Пароли не совпадают")
        email = str(request.email).lower()
        username = request.username.strip()
        now = self._now().isoformat()
        try:
            with self._connect() as db:
                cursor = db.execute(
                    "INSERT INTO users(email, username, phone, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (email, username, request.phone, self._hash_password(request.password), now),
                )
                row = db.execute("SELECT * FROM users WHERE id = ?", (cursor.lastrowid,)).fetchone()
                return self.public_user(row)
        except sqlite3.IntegrityError as exc:
            message = str(exc).lower()
            if "email" in message:
                raise HTTPException(409, "Этот email уже зарегистрирован") from exc
            raise HTTPException(409, "Это имя пользователя уже занято") from exc

    def authenticate(self, request: LoginRequest) -> dict:
        identifier = request.identifier.strip().lower()
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM users WHERE lower(email) = ? OR lower(username) = ?",
                (identifier, identifier),
            ).fetchone()
        if row is None:
            raise HTTPException(401, "Пользователь с таким email или именем не найден")
        if not self._verify_password(request.password, row["password_hash"]):
            raise HTTPException(401, "Неверный пароль")
        return self.public_user(row)

    def create_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = self._now()
        with self._connect() as db:
            db.execute("DELETE FROM sessions WHERE expires_at < ?", (now.isoformat(),))
            db.execute(
                "INSERT INTO sessions(token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
                (self._token_hash(token), user_id, (now + SESSION_TTL).isoformat(), now.isoformat()),
            )
        return token

    @staticmethod
    def _token_hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def user_by_token(self, token: str | None) -> dict | None:
        if not token:
            return None
        with self._connect() as db:
            row = db.execute(
                """SELECT u.* FROM users u JOIN sessions s ON s.user_id = u.id
                   WHERE s.token_hash = ? AND s.expires_at > ?""",
                (self._token_hash(token), self._now().isoformat()),
            ).fetchone()
        return self.public_user(row) if row else None

    def delete_session(self, token: str | None) -> None:
        if token:
            with self._connect() as db:
                db.execute("DELETE FROM sessions WHERE token_hash = ?", (self._token_hash(token),))

    def update_phone(self, user_id: int, phone: str) -> dict:
        with self._connect() as db:
            cursor = db.execute("UPDATE users SET phone = ? WHERE id = ?", (phone, user_id))
            if cursor.rowcount == 0:
                raise HTTPException(404, "Пользователь не найден")
            row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return self.public_user(row)

    def load_chat_history(self, user_id: int, session_id: str) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT payload FROM chat_history WHERE user_id = ? AND session_id = ? ORDER BY position",
                (user_id, session_id),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def save_chat_history(self, user_id: int, session_id: str, history: list[dict]) -> None:
        # История ограничена политикой агента и хранится атомарно.
        with self._connect() as db:
            db.execute("DELETE FROM chat_history WHERE user_id = ? AND session_id = ?", (user_id, session_id))
            db.executemany(
                "INSERT INTO chat_history(user_id, session_id, position, payload) VALUES (?, ?, ?, ?)",
                [(user_id, session_id, index, json.dumps(message, ensure_ascii=False, default=str))
                 for index, message in enumerate(history[-30:])],
            )

    def display_chat_history(self, user_id: int, session_id: str) -> list[dict]:
        """Возвращает сообщения и трассировку финальных ответов для UI."""
        history = self.load_chat_history(user_id, session_id)
        visible = []
        for message in history:
            if message.get("role") not in {"user", "assistant"} or not message.get("content"):
                continue
            item = {"role": message["role"], "content": message.get("content")}
            if message["role"] == "assistant":
                item["steps"] = message.get("steps", [])
                item["explanation"] = message.get("explanation", "")
            visible.append(item)
        return visible


def set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE, token, max_age=int(SESSION_TTL.total_seconds()),
        httponly=True, samesite="lax", secure=False, path="/",
    )


def require_user(request: Request) -> dict:
    user = request.app.state.auth.user_by_token(request.cookies.get(SESSION_COOKIE))
    if user is None:
        raise HTTPException(401, "Требуется войти в аккаунт")
    return user
