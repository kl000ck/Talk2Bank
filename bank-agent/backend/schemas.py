"""Схемы API и трассировки работы агента."""
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.bank.models import PaymentDraft, PaymentResult

ChatStatus = Literal["answer", "needs_clarification", "needs_confirmation", "refused", "error"]
ConfirmStatus = Literal["confirmed", "cancelled", "expired", "failed", "awaiting_confirmation", "awaiting_sms", "invalid_code"]


class StepRecord(BaseModel):
    """Один шаг цепочки — показывается пользователю в UI и попадает в объяснение."""
    index: int
    kind: Literal["normalize", "classify", "model_call", "tool_call", "decision", "error"]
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
    status: Literal["awaiting_confirmation", "awaiting_sms", "pending", "confirmed", "cancelled", "expired", "failed"] = "awaiting_confirmation"
    # До явного «да» SMS/API-подтверждение не запускается.
    sms_required: bool = False
    phone_masked: str | None = None              # +37 ••• •••-45-67
    phone: str = Field(default="", exclude=True, repr=False)  # только внутри сервера, в API не попадает
    sms_sent_at: datetime | None = None
    sms_debug_code: str | None = None            # только mock + SMS_DEBUG/TEST_MODE
    sms_attempts_left: int | None = None


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=2000)


class ConfirmResponse(BaseModel):
    action_id: str
    status: ConfirmStatus
    message: str
    result: PaymentResult | None = None
    phone_masked: str | None = None
    sms_debug_code: str | None = None
    sms_attempts_left: int | None = None


class ChatResponse(BaseModel):
    session_id: str
    status: ChatStatus
    message: str
    explanation: str = ""
    steps: list[StepRecord] = Field(default_factory=list)
    pending_action: PendingAction | None = None
    resolved_action: ConfirmResponse | None = None  # платёж подтверждён/отменён текстом «да/нет» или SMS-кодом


class ConfirmRequest(BaseModel):
    action_id: str
    confirm: bool
    code: str | None = Field(default=None, max_length=12, description="SMS-код подтверждения")


class ResendSmsRequest(BaseModel):
    action_id: str


class DemoOutageRequest(BaseModel):
    enabled: bool = False
    operation: Literal[
        "get_account", "search_transactions", "find_counterparty",
        "create_payment_draft", "execute_payment", "all"
    ] = "get_account"


class TestTopUpRequest(BaseModel):
    """Запрос управляющей функции тестового режима, не инструмент агента."""
    amount: Decimal = Field(gt=0, max_digits=18, decimal_places=2)
    purpose: str = Field(default="Тестовое пополнение", min_length=3, max_length=200)
