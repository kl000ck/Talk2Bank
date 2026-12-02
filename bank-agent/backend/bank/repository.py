"""Слой абстракции доступа к банковским данным.
Чтобы подключить реальный банк — реализуйте BankRepository и подмените в main.py."""
from abc import ABC, abstractmethod
from datetime import date
from decimal import Decimal

from backend.bank.models import (Account, Counterparty, PaymentDraft,
                                 PaymentResult, Transaction)


class BankRepository(ABC):
    @abstractmethod
    def get_account(self) -> Account: ...

    @abstractmethod
    def search_transactions(self, date_from: date | None = None, date_to: date | None = None,
                            counterparty_query: str | None = None, direction: str = "any",
                            min_amount: Decimal | None = None, max_amount: Decimal | None = None,
                            text_query: str | None = None) -> list[Transaction]: ...

    @abstractmethod
    def find_counterparties(self, query: str) -> list[Counterparty]: ...

    @abstractmethod
    def list_counterparties(self) -> list[Counterparty]:
        """Все контрагенты клиента — для выбора и подсказок."""

    @abstractmethod
    def get_counterparty(self, counterparty_id: str) -> Counterparty | None: ...

    @abstractmethod
    def create_payment_draft(self, counterparty_id: str, amount: Decimal, purpose: str) -> PaymentDraft:
        """Готовит платёж БЕЗ списания средств."""

    @abstractmethod
    def execute_payment(self, draft: PaymentDraft) -> PaymentResult:
        """Проводит платёж. Идемпотентен по draft.idempotency_key. Вызывается только после подтверждения."""

    @abstractmethod
    def top_up_for_test(self, amount: Decimal, purpose: str) -> Transaction:
        """Зачисляет тестовые средства.

        Это административная операция тестового режима, а не инструмент агента.
        В production-реализации такой метод не должен использоваться.
        """
