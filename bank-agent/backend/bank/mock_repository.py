"""Mock-реализация банка с данными вымышленного ИП. Даты — относительно сегодняшнего дня."""
import re
import uuid
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from backend.bank.models import (Account, BankError, Counterparty,
                                 PaymentDraft, PaymentResult, Transaction)
from backend.bank.matching import norm, rank
from backend.bank.repository import BankRepository

D = Decimal


def _norm(s: str) -> str:
    s = re.sub(r"[«»\"'.,]", " ", s.lower())
    s = re.sub(r"\b(ооо|ип|ао|пао)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class MockBankRepository(BankRepository):
    def __init__(self, outage: bool = False):
        self.outage = outage  # имитация недоступности банка (для демо обработки ошибок)
        self._account = Account(account_id="acc_main", owner="ИП Петров Сергей Иванович",
                                number="40802810000000000001", balance=D("385200.50"))
        self._counterparties = [
            Counterparty(counterparty_id="cp_001", name="ООО «Ромашка»", inn="7701000001",
                         account_number="40702810100000000011", bik="044525225", category="supplier"),
            Counterparty(counterparty_id="cp_002", name="ООО «Ромашка-Опт»", inn="7701000002",
                         account_number="40702810100000000012", bik="044525225", category="supplier"),
            Counterparty(counterparty_id="cp_003", name="ИП Иванов Алексей Андреевич", inn="770100000003",
                         account_number="40802810200000000013", bik="044525225", category="rent"),
            Counterparty(counterparty_id="cp_004", name="ООО «ТехноСнаб»", inn="7701000004",
                         account_number="40702810300000000014", bik="044525225", category="supplier"),
            Counterparty(counterparty_id="cp_005", name="ФНС России (налоги)", inn="7707329152",
                         account_number="03100643000000018500", bik="014501001", category="tax"),
        ]
        today = date.today()
        rows = [  # (дней назад, сумма, cp_id, назначение, категория)
            (2, D("120000"), "cp_004", "Оплата по договору поставки №12", "income"),
            (5, D("-45000"), "cp_001", "Оплата по счёту №77 за материалы", "supplier"),
            (9, D("-60000"), "cp_003", "Аренда офиса за месяц", "rent"),
            (14, D("-15500"), "cp_002", "Оплата по счёту №31 за упаковку", "supplier"),
            (20, D("-22000"), "cp_005", "УСН, авансовый платёж", "tax"),
            (27, D("98000"), "cp_004", "Оплата по договору поставки №11", "income"),
            (35, D("-45000"), "cp_001", "Оплата по счёту №64 за материалы", "supplier"),
            (39, D("-60000"), "cp_003", "Аренда офиса за месяц", "rent"),
            (48, D("150000"), "cp_004", "Оплата по договору поставки №10", "income"),
        ]
        cps = {c.counterparty_id: c for c in self._counterparties}
        self._transactions = [
            Transaction(tx_id=f"tx_{i:03d}", date=today - timedelta(days=d), amount=a,
                        counterparty_id=cp, counterparty_name=cps[cp].name, purpose=p, category=cat)
            for i, (d, a, cp, p, cat) in enumerate(rows, 1)
        ]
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
        return sorted(res, key=lambda t: t.date, reverse=True)

    def find_counterparties(self, query: str) -> list[Counterparty]:
        self._check_available()
        """Нечёткий поиск (падежи, опечатки, ООО/ИП); результат отсортирован по точности."""
        return [c for _, c in rank(query, self._counterparties)]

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
                            purpose=purpose, balance_before=bal, balance_after=bal - amount,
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
            purpose=draft.purpose, category=draft.counterparty.category))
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
