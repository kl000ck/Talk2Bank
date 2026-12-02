"""Персистентный банк, изолированный по user_id.

Каждый пользователь закрепляется за одним из синтетических демо-профилей. При первом
обращении счёт, синтетический остаток, контрагенты и исполненные платёжные документы
клиента загружаются в SQLite. Дальнейшие платежи и тестовые пополнения
сохраняются поверх этого снимка.

Старые базы с вымышленным счётом автоматически пересоздаются: у строки нет
``profile_id``, поэтому она считается устаревшей.
"""
from __future__ import annotations

import sqlite3
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

from backend.bank.dataset import CURRENCY, categorize, get_dataset
from backend.bank.matching import norm, rank
from backend.bank.models import Account, BankError, Counterparty, PaymentDraft, PaymentResult, Transaction
from backend.bank.repository import BankRepository


class UserBankRepository(BankRepository):
    def __init__(self, user_id: int, owner: str, db_path: Path, outage: bool = False,
                 client_id: int | None = None, outage_operation: str = "all"):
        self.user_id = user_id
        self.db_path = db_path
        self.outage = outage
        self.outage_operation = outage_operation
        self.dataset = get_dataset()
        self.profile = (self.dataset.profile(client_id) if client_id is not None
                        else self.dataset.demo_profile_for_user(user_id))
        self.client_id = self.profile.client_id
        # owner (username) оставлен в сигнатуре; владелец — синтетический демо-профиль.
        self._owner = owner
        self._counterparties = self.dataset.counterparties_for(self.profile)
        self._counterparties_by_id = {item.counterparty_id: item for item in self._counterparties}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS bank_accounts (
                    user_id INTEGER PRIMARY KEY,
                    profile_id TEXT NOT NULL DEFAULT '',
                    account_id TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    number TEXT NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'BYN',
                    balance TEXT NOT NULL DEFAULT '0',
                    bank_name TEXT NOT NULL DEFAULT '',
                    bic TEXT NOT NULL DEFAULT '',
                    client_unp TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS bank_transactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    tx_id TEXT NOT NULL,
                    tx_date TEXT NOT NULL,
                    amount TEXT NOT NULL,
                    counterparty_id TEXT,
                    counterparty_name TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'other',
                    UNIQUE(user_id, tx_id)
                );
                CREATE TABLE IF NOT EXISTS bank_payments (
                    user_id INTEGER NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    PRIMARY KEY(user_id, idempotency_key)
                );
                """
            )
            # Миграция старых баз: добавляем колонки снимка демо-данных.
            columns = {row["name"] for row in db.execute("PRAGMA table_info(bank_accounts)")}
            for name, ddl in {
                "profile_id": "TEXT NOT NULL DEFAULT ''",
                "currency": "TEXT NOT NULL DEFAULT 'BYN'",
                "bank_name": "TEXT NOT NULL DEFAULT ''",
                "bic": "TEXT NOT NULL DEFAULT ''",
                "client_unp": "TEXT NOT NULL DEFAULT ''",
            }.items():
                if name not in columns:
                    db.execute(f"ALTER TABLE bank_accounts ADD COLUMN {name} {ddl}")

            row = db.execute("SELECT * FROM bank_accounts WHERE user_id = ?", (self.user_id,)).fetchone()
            if row is None or row["profile_id"] != str(self.client_id):
                self._seed(db)
            else:
                # Снимок данных мог обновиться — синхронизируем реквизиты, не трогая баланс.
                seed = self.profile.primary_account
                db.execute(
                    """UPDATE bank_accounts
                       SET account_id = ?, owner = ?, number = ?, currency = ?, bank_name = ?,
                           bic = ?, client_unp = ?
                       WHERE user_id = ?""",
                    (f"acc_{self.client_id}", self.profile.name, seed.number, self.dataset.currency,
                     self.dataset.bank_name, self.dataset.bic, self.profile.unp, self.user_id),
                )

    def _seed(self, db: sqlite3.Connection) -> None:
        """Загружает счёт, баланс и историю синтетического демо-профиля."""
        seed = self.profile.primary_account
        db.execute("DELETE FROM bank_transactions WHERE user_id = ?", (self.user_id,))
        db.execute("DELETE FROM bank_payments WHERE user_id = ?", (self.user_id,))
        db.execute("DELETE FROM bank_accounts WHERE user_id = ?", (self.user_id,))
        db.execute(
            """INSERT INTO bank_accounts(user_id, profile_id, account_id, owner, number, currency,
                                         balance, bank_name, bic, client_unp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (self.user_id, str(self.client_id), f"acc_{self.client_id}", self.profile.name,
             seed.number, self.dataset.currency, str(seed.balance), self.dataset.bank_name,
             self.dataset.bic, self.profile.unp),
        )
        db.executemany(
            """INSERT OR IGNORE INTO bank_transactions(user_id, tx_id, tx_date, amount, counterparty_id,
                                                       counterparty_name, purpose, category)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [(self.user_id, tx.tx_id, tx.date.isoformat(), str(tx.amount), tx.counterparty_id,
              tx.counterparty_name, tx.purpose, tx.category) for tx in self.profile.transactions],
        )

    def _check_available(self, operation: str) -> None:
        blocked = self.outage and self.outage_operation in ("all", operation)
        if blocked:
            labels = {
                "get_account": "получить баланс и реквизиты",
                "search_transactions": "получить операции",
                "find_counterparty": "найти контрагента",
                "get_counterparty": "получить реквизиты контрагента",
                "check_funds": "проверить остаток перед платежом",
                "create_payment_draft": "подготовить черновик платежа",
                "execute_payment": "провести подтверждённый платёж",
                "top_up_for_test": "зачислить тестовые средства",
            }
            action = labels.get(operation, "выполнить операцию")
            raise BankError("BANK_UNAVAILABLE", f"Банк недоступен: не удалось {action}: банк вернул ошибку 500. "
                            "Деньги не изменены. Попробуйте повторить позже; "
                            "для платежа можно сначала проверить баланс или операции.")

    def get_account(self) -> Account:
        self._check_available("get_account")
        with self._connect() as db:
            row = db.execute("SELECT * FROM bank_accounts WHERE user_id = ?", (self.user_id,)).fetchone()
        return Account(
            account_id=row["account_id"], owner=row["owner"], number=row["number"],
            currency=row["currency"] or CURRENCY, balance=Decimal(row["balance"] or "0"),
            client_id=row["profile_id"] or None, client_unp=row["client_unp"] or None,
            bank_name=row["bank_name"] or None, bic=row["bic"] or None,
        )

    @staticmethod
    def _transaction(row: sqlite3.Row) -> Transaction:
        return Transaction(tx_id=row["tx_id"], date=date.fromisoformat(row["tx_date"]), amount=Decimal(row["amount"]),
                           counterparty_id=row["counterparty_id"], counterparty_name=row["counterparty_name"],
                           purpose=row["purpose"], category=row["category"])

    def search_transactions(self, date_from=None, date_to=None, counterparty_query=None, direction="any",
                            min_amount=None, max_amount=None, text_query=None) -> list[Transaction]:
        self._check_available("search_transactions")
        with self._connect() as db:
            rows = db.execute("SELECT * FROM bank_transactions WHERE user_id = ? ORDER BY tx_date DESC, id DESC", (self.user_id,)).fetchall()
        result = []
        cp_ids = ({c.counterparty_id for _, c in rank(counterparty_query, self._counterparties)}
                  if counterparty_query else None)
        for row in rows:
            transaction = self._transaction(row)
            if date_from and transaction.date < date_from: continue
            if date_to and transaction.date > date_to: continue
            if cp_ids is not None and transaction.counterparty_id not in cp_ids: continue
            if direction == "in" and transaction.amount <= 0: continue
            if direction == "out" and transaction.amount >= 0: continue
            if min_amount is not None and abs(transaction.amount) < min_amount: continue
            if max_amount is not None and abs(transaction.amount) > max_amount: continue
            if text_query and norm(text_query) not in norm(f"{transaction.purpose} {transaction.category}"): continue
            result.append(transaction)
        return result

    def find_counterparties(self, query: str) -> list[Counterparty]:
        self._check_available("find_counterparty")
        """Нечёткий поиск (падежи, опечатки, ООО/ИП), результат отсортирован по точности."""
        return [counterparty for _, counterparty in rank(query, self._counterparties)]

    def get_counterparty(self, counterparty_id: str) -> Counterparty | None:
        self._check_available("get_counterparty")
        return self._counterparties_by_id.get(counterparty_id)

    def create_payment_draft(self, counterparty_id: str, amount: Decimal, purpose: str) -> PaymentDraft:
        self._check_available("create_payment_draft")
        counterparty = self.get_counterparty(counterparty_id)
        if counterparty is None:
            raise BankError("COUNTERPARTY_NOT_FOUND", f"Контрагент {counterparty_id} не найден.")
        account = self.get_account()
        balance = account.balance
        if amount > balance:
            raise BankError("INSUFFICIENT_FUNDS", f"Недостаточно средств: нужно {amount}, доступно {balance}.")
        return PaymentDraft(draft_id=f"drf_{uuid.uuid4().hex[:8]}", idempotency_key=uuid.uuid4().hex,
                            from_account_id=account.account_id, counterparty=counterparty, amount=amount,
                            currency=account.currency, purpose=purpose, balance_before=balance,
                            balance_after=balance - amount, created_at=datetime.now(timezone.utc))

    def execute_payment(self, draft: PaymentDraft) -> PaymentResult:
        self._check_available("execute_payment")
        with self._connect() as db:
            existing = db.execute("SELECT result_json FROM bank_payments WHERE user_id = ? AND idempotency_key = ?",
                                  (self.user_id, draft.idempotency_key)).fetchone()
            if existing:
                return PaymentResult.model_validate_json(existing["result_json"])
            row = db.execute("SELECT balance FROM bank_accounts WHERE user_id = ?", (self.user_id,)).fetchone()
            balance = Decimal(row["balance"])
            if draft.amount > balance:
                raise BankError("INSUFFICIENT_FUNDS", "За время подтверждения баланс изменился — средств не хватает.")
            balance -= draft.amount
            now = datetime.now(timezone.utc)
            result = PaymentResult(payment_id=f"pay_{uuid.uuid4().hex[:8]}", status="executed", executed_at=now,
                                   amount=draft.amount, counterparty_name=draft.counterparty.name, balance_after=balance)
            db.execute("UPDATE bank_accounts SET balance = ? WHERE user_id = ?", (str(balance), self.user_id))
            db.execute("""INSERT INTO bank_transactions(user_id, tx_id, tx_date, amount, counterparty_id, counterparty_name, purpose, category)
                         VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                       (self.user_id, f"tx_{uuid.uuid4().hex[:8]}", now.date().isoformat(), str(-draft.amount),
                        draft.counterparty.counterparty_id, draft.counterparty.name, draft.purpose,
                        categorize(draft.purpose)))
            db.execute("INSERT INTO bank_payments(user_id, idempotency_key, result_json) VALUES (?, ?, ?)",
                       (self.user_id, draft.idempotency_key, result.model_dump_json()))
            return result

    def top_up_for_test(self, amount: Decimal, purpose: str) -> Transaction:
        """Атомарно зачисляет тестовые деньги и записывает входящую операцию.

        Метод вызывается только отдельным endpoint тестового режима. В реестр
        инструментов агента он намеренно не входит.
        """
        self._check_available("top_up_for_test")
        if amount <= 0:
            raise BankError("INVALID_AMOUNT", "Сумма пополнения должна быть больше нуля.")
        transaction = Transaction(
            tx_id=f"tx_{uuid.uuid4().hex[:8]}", date=date.today(), amount=amount,
            counterparty_name="Тестовое пополнение", purpose=purpose, category="income",
        )
        with self._connect() as db:
            row = db.execute("SELECT balance FROM bank_accounts WHERE user_id = ?", (self.user_id,)).fetchone()
            balance = Decimal(row["balance"] or "0") + amount
            db.execute("UPDATE bank_accounts SET balance = ? WHERE user_id = ?", (str(balance), self.user_id))
            db.execute(
                """INSERT INTO bank_transactions(user_id, tx_id, tx_date, amount, counterparty_name, purpose, category)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (self.user_id, transaction.tx_id, transaction.date.isoformat(), str(amount),
                 transaction.counterparty_name, purpose, transaction.category),
            )
        return transaction
