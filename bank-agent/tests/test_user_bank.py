from decimal import Decimal

import pytest

from backend.bank.models import BankError
from backend.bank.user_repository import UserBankRepository


def test_user_banks_are_isolated_and_persistent(tmp_path):
    db = tmp_path / "bank.sqlite3"
    first = UserBankRepository(1, "first", db)
    second = UserBankRepository(2, "second", db)

    assert first.get_account().balance == Decimal("0")
    assert second.get_account().balance == Decimal("0")
    assert first.search_transactions() == []
    assert second.search_transactions() == []

    # Прямое зачисление имитирует банковское событие и проверяет изоляцию.
    with first._connect() as connection:  # noqa: SLF001 - тест persistence boundary
        connection.execute("UPDATE bank_accounts SET balance = '1000' WHERE user_id = 1")
        connection.execute(
            """INSERT INTO bank_transactions(user_id, tx_id, tx_date, amount, counterparty_name, purpose, category)
               VALUES (1, 'tx_in', '2026-11-30', '1000', 'Клиент', 'Оплата заказа', 'income')"""
        )

    reopened = UserBankRepository(1, "first", db)
    assert reopened.get_account().balance == Decimal("1000")
    assert len(reopened.search_transactions()) == 1
    assert second.get_account().balance == Decimal("0")
    assert second.search_transactions() == []


def test_test_top_up_is_isolated_persistent_and_recorded(tmp_path):
    db = tmp_path / "bank.sqlite3"
    first = UserBankRepository(1, "first", db)
    second = UserBankRepository(2, "second", db)

    transaction = first.top_up_for_test(Decimal("1250.50"), "Проверка платежа")

    assert transaction.amount == Decimal("1250.50")
    assert first.get_account().balance == Decimal("1250.50")
    assert first.search_transactions()[0].purpose == "Проверка платежа"
    assert second.get_account().balance == Decimal("0")
    assert UserBankRepository(1, "first", db).get_account().balance == Decimal("1250.50")


def test_test_top_up_rejects_non_positive_amount(tmp_path):
    repo = UserBankRepository(1, "first", tmp_path / "bank.sqlite3")
    with pytest.raises(BankError, match="больше нуля"):
        repo.top_up_for_test(Decimal("0"), "Не должно пройти")
