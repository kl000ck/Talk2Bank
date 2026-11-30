"""Хранилище ожидающих подтверждения действий (in-memory; для продакшена — Redis/БД)."""
import uuid
from datetime import datetime, timedelta, timezone

from backend.bank.models import PaymentDraft
from backend.schemas import PendingAction


class PendingStore:
    def __init__(self, ttl_s: int):
        self.ttl = timedelta(seconds=ttl_s)
        self._items: dict[str, PendingAction] = {}

    def create(self, session_id: str, draft: PaymentDraft) -> PendingAction:
        a = PendingAction(action_id=f"act_{uuid.uuid4().hex[:10]}", session_id=session_id, draft=draft,
                          created_at=datetime.now(timezone.utc))
        self._items[a.action_id] = a
        return a

    def get(self, action_id: str) -> PendingAction | None:
        a = self._items.get(action_id)
        if a and a.status == "pending" and datetime.now(timezone.utc) - a.created_at > self.ttl:
            a.status = "expired"
        return a

    def cancel_others(self, session_id: str, keep_id: str) -> None:
        """Одновременно живёт один неподтверждённый платёж на сессию."""
        for a in self._items.values():
            if a.session_id == session_id and a.action_id != keep_id and a.status == "pending":
                a.status = "cancelled"
