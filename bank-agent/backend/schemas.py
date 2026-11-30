"""Схемы API и трассировки работы агента."""
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.bank.models import PaymentDraft, PaymentResult

ChatStatus = Literal["answer", "needs_clarification", "needs_confirmation", "refused", "error"]


class StepRecord(BaseModel):
    """Один шаг цепочки — показывается пользователю в UI и попадает в объяснение."""
    index: int
    kind: Literal["classify", "model_call", "tool_call", "decision", "error"]
    title: str
    detail: dict[str, Any] = Field(default_factory=dict)
    model: str | None = None
    ok: bool = True


class PendingAction(BaseModel):
    action_id: str
    session_id: str
    type: Literal["payment"] = "payment"
    draft: PaymentDraft
    created_at: datetime
    status: Literal["pending", "confirmed", "cancelled", "expired", "failed"] = "pending"


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=2000)


class ConfirmResponse(BaseModel):
    action_id: str
    status: Literal["confirmed", "cancelled", "expired", "failed"]
    message: str
    result: PaymentResult | None = None


class ChatResponse(BaseModel):
    session_id: str
    status: ChatStatus
    message: str
    explanation: str = ""
    steps: list[StepRecord] = Field(default_factory=list)
    pending_action: PendingAction | None = None
    resolved_action: ConfirmResponse | None = None  # платёж подтверждён/отменён текстом «да/нет»


class ConfirmRequest(BaseModel):
    action_id: str
    confirm: bool
