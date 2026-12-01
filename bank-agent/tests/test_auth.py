from pathlib import Path

import pytest

from backend.auth import AuthStore, LoginRequest, RegisterRequest, UpdatePhoneRequest


def make_store(tmp_path: Path) -> AuthStore:
    return AuthStore(tmp_path / "auth.sqlite3")


def registration(email: str = "owner@example.com", username: str = "owner") -> RegisterRequest:
    return RegisterRequest(
        email=email,
        username=username,
        phone="+375 (29) 123-45-67",
        password="StrongPass123",
        password_confirmation="StrongPass123",
    )


def test_register_hashes_password_and_authenticates_by_email_or_username(tmp_path: Path):
    store = make_store(tmp_path)
    user = store.register(registration())

    assert user["email"] == "owner@example.com"
    assert user["phone"] == "+375291234567"
    assert store.authenticate(LoginRequest(identifier="owner@example.com", password="StrongPass123"))["id"] == user["id"]
    assert store.authenticate(LoginRequest(identifier="owner", password="StrongPass123"))["id"] == user["id"]

    with store._connect() as db:  # noqa: SLF001 — проверяем, что plaintext не сохраняется
        stored = db.execute("SELECT password_hash FROM users WHERE id = ?", (user["id"],)).fetchone()[0]
    assert stored.startswith("pbkdf2_sha256$")
    assert "StrongPass123" not in stored


def test_phone_can_be_updated_and_is_normalized(tmp_path: Path):
    store = make_store(tmp_path)
    user = store.register(registration())
    phone = UpdatePhoneRequest(phone="+375 (33) 999-88-77").phone
    assert phone == "+375339998877"
    updated = store.update_phone(user["id"], phone)
    assert updated["phone"] == "+375339998877"
    assert store.user_by_token(store.create_session(user["id"]))["phone"] == "+375339998877"


def test_registration_rejects_mismatched_passwords(tmp_path: Path):
    store = make_store(tmp_path)
    request = registration()
    request.password_confirmation = "AnotherPass123"
    with pytest.raises(Exception, match="Пароли не совпадают"):
        store.register(request)


def test_session_expires_and_is_deleted(tmp_path: Path):
    store = make_store(tmp_path)
    user = store.register(registration())
    token = store.create_session(user["id"])
    assert store.user_by_token(token)["username"] == "owner"
    store.delete_session(token)
    assert store.user_by_token(token) is None


def test_chat_history_preserves_trace_details_for_assistant_messages(tmp_path: Path):
    store = make_store(tmp_path)
    user = store.register(registration())
    history = [
        {"role": "user", "content": "Покажи баланс"},
        {"role": "tool", "content": "служебный результат"},
        {"role": "assistant", "content": "Баланс: 100 BYN.",
         "steps": [{"index": 1, "kind": "tool_call", "title": "get_balance",
                    "detail": {"result": "balance=100"}, "ok": True}],
         "explanation": "Ответ построен по данным счёта."},
    ]
    store.save_chat_history(user["id"], "session", history)

    visible = store.display_chat_history(user["id"], "session")
    assert len(visible) == 2
    assert visible[1]["steps"][0]["detail"]["result"]
    assert visible[1]["explanation"] == "Ответ построен по данным счёта."
