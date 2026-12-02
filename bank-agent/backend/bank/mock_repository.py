"""In-memory банк для тестов и демо, заполненный реальными данными VADAROD.

Данные берутся из ``backend/bank/data/hakaton_2026.json``: клиент, его счета,
контрагенты и исполненные платёжные документы. Класс не используется в
production-пути FastAPI (там ``UserBankRepository``), но позволяет прогонять
агентские сценарии без SQLite.
"""
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal

from backend.bank.dataset import categorize, get_dataset
from backend.bank.matching import norm, rank
from backend.bank.models import (Account, BankError, Counterparty,
                                 PaymentDraft, PaymentResult, Transaction)
from backend.bank.repository import BankRepository

D = Decimal


class MockBankRepository(BankRepository):
    def __init__(self, outage: bool = False, client_id: int | None = None):
        self.outage = outage  # имитация недоступности банка (для демо обработки ошибок)
        dataset = get_dataset()
        self.client_id = client_id or dataset.demo_client_ids[0]
        self.profile = dataset.profile(self.client_id)
        seed = self.profile.primary_account
        self._account = Account(
            account_id=f"acc_{self.profile.client_id}",
            owner=self.profile.name,
            number=seed.number,
            currency=dataset.currency,
            balance=seed.balance,
            client_id=str(self.profile.client_id),
            client_unp=self.profile.unp,
            bank_name=dataset.bank_name,
            bic=dataset.bic,
        )
        self._counterparties = dataset.counterparties_for(self.profile)
        self._transactions = list(self.profile.transactions)
        self._executed: dict[str, PaymentResult] = {}  # idempotency_key -> результат

    def _check_available(self) -> None:
        if self.outage:
            raise BankError("BANK_UNAVAILABLE", "Банковский сервис временно недоступен. Попробуйте позже.")

    def get_account(self) -> Account:
        self._check_available()
        return self._account

    def search_transactions(self, date_from=None, date_to=None, counterparty_query=None, direction="any",
                            min_amount=None, max_amount=None, text_query=None) -> list[Transaction]:
        self._check_available()
        res = []
        cp_ids = ({c.counterparty_id for _, c in rank(counterparty_query, self._counterparties)}
                  if counterparty_query else None)
        for t in self._transactions:
            if date_from and t.date < date_from: continue
            if date_to and t.date > date_to: continue
            if cp_ids is not None and t.counterparty_id not in cp_ids: continue
            if direction == "in" and t.amount <= 0: continue
            if direction == "out" and t.amount >= 0: continue
            if min_amount is not None and abs(t.amount) < min_amount: continue
            if max_amount is not None and abs(t.amount) > max_amount: continue
            if text_query and norm(text_query) not in norm(t.purpose): continue
            res.append(t)
        return sorted(res, key=lambda t: (t.date, t.tx_id), reverse=True)

    def find_counterparties(self, query: str) -> list[Counterparty]:
        self._check_available()
        """Нечёткий поиск (падежи, опечатки, ООО/ИП); результат отсортирован по точности."""
        return [c for _, c in rank(query, self._counterparties)]

    def list_counterparties(self) -> list[Counterparty]:
        self._check_available()
        return sorted(self._counterparties, key=lambda c: c.name)

    def get_counterparty(self, counterparty_id: str) -> Counterparty | None:
        self._check_available()
        return next((c for c in self._counterparties if c.counterparty_id == counterparty_id), None)

    def create_payment_draft(self, counterparty_id: str, amount: Decimal, purpose: str) -> PaymentDraft:
        self._check_available()
        cp = self.get_counterparty(counterparty_id)
        if cp is None:
            raise BankError("COUNTERPARTY_NOT_FOUND", f"Контрагент {counterparty_id} не найден.")
        bal = self._account.balance
        if amount > bal:
            raise BankError("INSUFFICIENT_FUNDS", f"Недостаточно средств: нужно {amount}, доступно {bal}.")
        return PaymentDraft(draft_id=f"drf_{uuid.uuid4().hex[:8]}", idempotency_key=uuid.uuid4().hex,
                            from_account_id=self._account.account_id, counterparty=cp, amount=amount,
                            currency=self._account.currency, purpose=purpose,
                            balance_before=bal, balance_after=bal - amount,
                            created_at=datetime.now(timezone.utc))

    def execute_payment(self, draft: PaymentDraft) -> PaymentResult:
        self._check_available()
        if draft.idempotency_key in self._executed:  # защита от двойного списания
            return self._executed[draft.idempotency_key]
        if draft.amount > self._account.balance:
            raise BankError("INSUFFICIENT_FUNDS", "За время подтверждения баланс изменился — средств не хватает.")
        self._account.balance -= draft.amount
        now = datetime.now(timezone.utc)
        self._transactions.append(Transaction(
            tx_id=f"tx_{uuid.uuid4().hex[:6]}", date=now.date(), amount=-draft.amount,
            counterparty_id=draft.counterparty.counterparty_id, counterparty_name=draft.counterparty.name,
            purpose=draft.purpose, category=categorize(draft.purpose)))
        result = PaymentResult(payment_id=f"pay_{uuid.uuid4().hex[:8]}", status="executed", executed_at=now,
                               amount=draft.amount, counterparty_name=draft.counterparty.name,
                               balance_after=self._account.balance)
        self._executed[draft.idempotency_key] = result
        return result

    def top_up_for_test(self, amount: Decimal, purpose: str) -> Transaction:
        """Отдельная функция тестового режима: пополняет mock-счёт без участия агента."""
        self._check_available()
        if amount <= 0:
            raise BankError("INVALID_AMOUNT", "Сумма пополнения должна быть больше нуля.")
        self._account.balance += amount
        transaction = Transaction(
            tx_id=f"tx_{uuid.uuid4().hex[:8]}", date=date.today(), amount=amount,
            counterparty_name="Тестовое пополнение", purpose=purpose, category="income",
        )
        self._transactions.append(transaction)
        return transaction
