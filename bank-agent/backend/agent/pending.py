"""Хранилище ожидающих подтверждения платежей (in-memory; для продакшена — Redis/БД).

Платёж нельзя провести без одноразового SMS-кода. Код хранится только как
HMAC-хеш; в ответ API попадает лишь при явном SMS_DEBUG=true или TEST_MODE=true
в локальном mock-демо.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

from backend.bank.models import PaymentDraft
from backend.phone import mask_phone
from backend.schemas import PendingAction

SmsCheckReason = Literal[
    "ok", "not_found", "not_issued", "expired", "code_expired", "invalid", "too_many_attempts"
]


@dataclass
class SmsChallenge:
    phone: str
    code_hash: bytes
    sent_at: datetime
    attempts: int = 0
    resends: int = 0


@dataclass(frozen=True)
class SmsCheck:
    ok: bool
    reason: SmsCheckReason
    attempts_left: int


class PendingStore:
    def __init__(self, ttl_s: int, sms_code_ttl_s: int = 300, sms_max_attempts: int = 3,
                 sms_resend_cooldown_s: int = 60, sms_max_resends: int = 5):
        self.ttl = timedelta(seconds=ttl_s)
        self.sms_ttl = timedelta(seconds=sms_code_ttl_s)
        self.resend_cooldown = timedelta(seconds=sms_resend_cooldown_s)
        self.max_attempts = max(1, sms_max_attempts)
        self.max_resends = max(0, sms_max_resends)
        self._secret = secrets.token_bytes(32)
        self._items: dict[str, PendingAction] = {}
        self._sms: dict[str, SmsChallenge] = {}

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _hash(self, action_id: str, code: str) -> bytes:
        return hmac.new(self._secret, f"{action_id}:{code}".encode(), hashlib.sha256).digest()

    def create(self, session_id: str, draft: PaymentDraft) -> PendingAction:
        a = PendingAction(action_id=f"act_{uuid.uuid4().hex[:10]}", session_id=session_id, draft=draft,
                          created_at=self._now(), status="awaiting_confirmation", sms_required=False)
        self._items[a.action_id] = a
        return a

    def get(self, action_id: str) -> PendingAction | None:
        a = self._items.get(action_id)
        if a and a.status in ("awaiting_confirmation", "pending", "awaiting_sms") and self._now() - a.created_at > self.ttl:
            a.status = "expired"
            self._sms.pop(action_id, None)
        return a

    def cancel(self, action_id: str) -> None:
        a = self._items.get(action_id)
        if a and a.status in ("awaiting_confirmation", "pending", "awaiting_sms"):
            a.status = "cancelled"
            a.sms_debug_code = None
            self._sms.pop(action_id, None)

    def cancel_others(self, session_id: str, keep_id: str) -> None:
        """Одновременно живёт один неподтверждённый платёж на сессию."""
        for a in self._items.values():
            if a.session_id == session_id and a.action_id != keep_id and a.status in ("awaiting_confirmation", "pending", "awaiting_sms"):
                a.status = "cancelled"
                a.sms_debug_code = None
                self._sms.pop(a.action_id, None)

    def issue_sms_code(self, action_id: str, phone: str, *, debug: bool = False,
                       resend: bool = False) -> tuple[str, int] | None:
        """Создаёт новый код и возвращает (код, сколько попыток осталось).

        None — действие уже не ждёт SMS, исчерпан лимит повторных отправок
        или не прошёл cooldown.
        """
        a = self.get(action_id)
        if a is None or a.status != "awaiting_sms":
            return None
        now = self._now()
        previous = self._sms.get(action_id)
        resends = 0
        if resend and previous:
            if now - previous.sent_at < self.resend_cooldown:
                return None
            if previous.resends >= self.max_resends:
                return None
            resends = previous.resends + 1
        code = f"{secrets.randbelow(1_000_000):06d}"
        self._sms[action_id] = SmsChallenge(phone=phone, code_hash=self._hash(action_id, code),
                                            sent_at=now, resends=resends)
        a.phone = phone
        a.phone_masked = mask_phone(phone)
        a.sms_sent_at = now
        a.sms_debug_code = code if debug else None
        a.sms_attempts_left = self.max_attempts
        return code, self.max_attempts

    def start_sms_challenge(self, action_id: str, phone: str) -> bool:
        """Переводит черновик в SMS-подтверждение после явного «да».

        Само создание черновика не меняет состояние платёжного процесса и не
        создаёт SMS-челлендж. Это отдельный переход, защищающий от отправки
        кода до показа черновика и согласия пользователя.
        """
        a = self.get(action_id)
        if a is None or a.status != "awaiting_confirmation":
            return False
        a.status = "awaiting_sms"
        a.sms_required = True
        a.phone = phone
        return True

    def resend_wait_s(self, action_id: str) -> int:
        """Сколько секунд осталось до разрешённой повторной отправки."""
        challenge = self._sms.get(action_id)
        if challenge is None:
            return 0
        left = self.resend_cooldown - (self._now() - challenge.sent_at)
        return max(0, int(left.total_seconds() + 0.999))

    def verify_sms_code(self, action_id: str, code: str) -> SmsCheck:
        a = self.get(action_id)
        if a is None:
            return SmsCheck(False, "not_found", 0)
        if a.status == "expired":
            return SmsCheck(False, "expired", 0)
        if a.status != "awaiting_sms":
            return SmsCheck(False, "not_found", a.sms_attempts_left or 0)
        challenge = self._sms.get(action_id)
        if challenge is None:
            return SmsCheck(False, "not_issued", 0)
        if self._now() - challenge.sent_at > self.sms_ttl:
            return SmsCheck(False, "code_expired", max(0, self.max_attempts - challenge.attempts))
        if challenge.attempts >= self.max_attempts:
            a.status = "cancelled"
            return SmsCheck(False, "too_many_attempts", 0)
        if not hmac.compare_digest(challenge.code_hash, self._hash(action_id, (code or "").strip())):
            challenge.attempts += 1
            left = max(0, self.max_attempts - challenge.attempts)
            a.sms_attempts_left = left
            if left == 0:
                a.status = "cancelled"
                a.sms_debug_code = None
                self._sms.pop(action_id, None)
                return SmsCheck(False, "too_many_attempts", 0)
            return SmsCheck(False, "invalid", left)
        a.status = "pending"
        a.sms_attempts_left = max(0, self.max_attempts - challenge.attempts)
        a.sms_debug_code = None
        return SmsCheck(True, "ok", a.sms_attempts_left)
