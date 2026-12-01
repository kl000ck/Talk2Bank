from decimal import Decimal
import sqlite3

import pytest

from backend.bank.models import BankError
from backend.bank.user_repository import UserBankRepository


def test_user_banks_are_seeded_isolated_and_persistent(tmp_path):
    db = tmp_path / "bank.sqlite3"
    first = UserBankRepository(1, "first", db)
    second = UserBankRepository(2, "second", db)

    assert first.client_id == 2000000020
    assert first.get_account().balance == Decimal("24950")
    assert len(first.search_transactions()) == 6
    assert second.client_id == 2000000021
    assert second.get_account().balance == Decimal("36750")
    assert len(second.search_transactions()) == 4

    # Прямое зачисление имитирует банковское событие и проверяет изоляцию.
    with first._connect() as connection:  # noqa: SLF001 - тест persistence boundary
        connection.execute("UPDATE bank_accounts SET balance = '26000' WHERE user_id = 1")
        connection.execute(
            """INSERT INTO bank_transactions(user_id, tx_id, tx_date, amount, counterparty_name, purpose, category)
               VALUES (1, 'tx_in', '2026-11-30', '1000', 'Клиент', 'Оплата заказа', 'income')"""
        )

    reopened = UserBankRepository(1, "first", db)
    assert reopened.get_account().balance == Decimal("26000")
    assert len(reopened.search_transactions()) == 7
    assert second.get_account().balance == Decimal("36750")
    assert len(second.search_transactions()) == 4


def test_demo_clients_are_assigned_deterministically(tmp_path):
    expected = {
        1: 2000000020,
        2: 2000000021,
        3: 2000000030,
        4: 2000000031,
        5: 2000000032,
        6: 2000000022,
        7: 2000000020,
    }
    db = tmp_path / "bank.sqlite3"
    for user_id, client_id in expected.items():
        assert UserBankRepository(user_id, f"user{user_id}", db).client_id == client_id


def test_payment_is_persistent_and_idempotent(tmp_path):
    db = tmp_path / "bank.sqlite3"
    repo = UserBankRepository(1, "first", db)

    draft = repo.create_payment_draft("CP-001", Decimal("1000"), "Оплата за товары")
    assert draft.counterparty.name == "ООО Альфа"
    assert draft.currency == "BYN"
    assert draft.balance_before == Decimal("24950")
    assert draft.balance_after == Decimal("23950")

    first = repo.execute_payment(draft)
    second = repo.execute_payment(draft)  # повторный вызов не списывает дважды
    assert first.payment_id == second.payment_id
    assert repo.get_account().balance == Decimal("23950")
    assert len(repo.search_transactions()) == 7

    reopened = UserBankRepository(1, "first", db)
    assert reopened.get_account().balance == Decimal("23950")
    assert reopened.search_transactions()[0].counterparty_id == "CP-001"


def test_test_top_up_is_isolated_persistent_and_recorded(tmp_path):
    db = tmp_path / "bank.sqlite3"
    first = UserBankRepository(1, "first", db)
    second = UserBankRepository(2, "second", db)

    transaction = first.top_up_for_test(Decimal("1250.50"), "Проверка платежа")

    assert transaction.amount == Decimal("1250.50")
    assert first.get_account().balance == Decimal("26200.50")
    assert first.search_transactions()[0].purpose == "Проверка платежа"
    assert second.get_account().balance == Decimal("36750")
    assert UserBankRepository(1, "first", db).get_account().balance == Decimal("26200.50")


def test_test_top_up_rejects_non_positive_amount(tmp_path):
    repo = UserBankRepository(1, "first", tmp_path / "bank.sqlite3")
    with pytest.raises(BankError, match="больше нуля"):
        repo.top_up_for_test(Decimal("0"), "Не должно пройти")


def test_old_fake_database_is_reseeded_with_real_client(tmp_path):
    """База прежней версии без profile_id должна автоматически замениться реальными данными."""
    db_path = tmp_path / "bank.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.execute(
            """CREATE TABLE bank_accounts (
                   user_id INTEGER PRIMARY KEY,
                   account_id TEXT NOT NULL,
                   owner TEXT NOT NULL,
                   number TEXT NOT NULL,
                   currency TEXT NOT NULL DEFAULT 'RUB',
                   balance TEXT NOT NULL DEFAULT '0'
               )"""
        )
        db.execute(
            """INSERT INTO bank_accounts(user_id, account_id, owner, number, currency, balance)
               VALUES (1, 'acc_main', 'ИП Петров Сергей Иванович', '40802810000000000001', 'RUB', '385200.50')"""
        )

    repo = UserBankRepository(1, "first", db_path)

    account = repo.get_account()
    assert account.client_id == "2000000020"
    assert account.owner == "Индивидуальный предприниматель Васин Александр Сергеевич"
    assert account.currency == "BYN"
    assert account.balance == Decimal("24950")
    assert len(repo.search_transactions()) == 6
