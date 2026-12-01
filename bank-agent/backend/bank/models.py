"""Доменные модели банка. Деньги — Decimal; отрицательная сумма транзакции = расход."""
from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, Field


class BankError(Exception):
    """Ошибка банковского API. code — машинно-читаемый, message — для пользователя."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class Account(BaseModel):
    account_id: str
    owner: str
    number: str
    currency: str = "BYN"
    balance: Decimal
    client_id: str | None = None
    client_unp: str | None = None
    bank_name: str | None = None
    bic: str | None = None


class Counterparty(BaseModel):
    counterparty_id: str
    name: str
    inn: str
    account_number: str
    bik: str
    category: str = "other"


class Transaction(BaseModel):
    tx_id: str
    date: date
    amount: Decimal  # >0 поступление, <0 списание
    counterparty_id: str | None = None
    counterparty_name: str
    purpose: str
    category: str = "other"


class PaymentDraft(BaseModel):
    draft_id: str
    idempotency_key: str
    from_account_id: str
    counterparty: Counterparty
    amount: Decimal = Field(gt=0)
    currency: str = "BYN"
    purpose: str
    balance_before: Decimal
    balance_after: Decimal
    created_at: datetime


class PaymentResult(BaseModel):
    payment_id: str
    status: str  # "executed"
    executed_at: datetime
    amount: Decimal
    counterparty_name: str
    balance_after: Decimal
