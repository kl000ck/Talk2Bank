"""Golden-кейсы на реальном хранилище приложения (UserBankRepository, SQLite).

Именно это хранилище подключено в backend/main.py. Пользователь получает
реального клиента VADAROD: счёт, остаток, контрагентов и исполненные документы.
"""
from decimal import Decimal

from backend.agent.core import BankAgent
from backend.agent.pending import PendingStore
from backend.agent.tools import build_registry
from backend.bank.user_repository import UserBankRepository
from backend.config import Settings
from backend.schemas import ChatRequest
from tests.test_golden import FakeRouter


def make_agent(db_path, user_id: int = 1) -> BankAgent:
    repo = UserBankRepository(user_id, "tester", db_path)
    settings = Settings(_env_file=None, log_file="logs/test.jsonl")
    return BankAgent(FakeRouter(), repo, build_registry(), PendingStore(60), settings,
                     phone="+375291234567")


def say(agent: BankAgent, text: str):
    return agent.handle_chat(ChatRequest(session_id="u", message=text))


def test_user_repository_seeds_real_client(tmp_path):
    repo = UserBankRepository(1, "tester", tmp_path / "bank.sqlite3")

    account = repo.get_account()
    assert account.client_id == "2000000020"
    assert account.owner == "Индивидуальный предприниматель Васин Александр Сергеевич"
    assert account.number == "BY02BPSB30121962750139330010"
    assert account.currency == "BYN"
    assert account.balance == Decimal("24950")
    assert account.bank_name == "ОАО 'СБЕР БАНК' Г.МИНСК"
    assert account.bic == "BPSBBY2X"

    transactions = repo.search_transactions()
    assert len(transactions) == 6
    assert {tx.counterparty_id for tx in transactions} == {"CP-001", "CP-002", "CP-003"}
    assert all(tx.amount < 0 for tx in transactions)

    assert [cp.counterparty_id for cp in repo.find_counterparties("альфе")] == ["CP-001"]
    assert repo.get_counterparty("CP-003").name == "ООО Гамма"


def test_purpose_inference_and_sms_payment_persist(tmp_path):
    db_path = tmp_path / "bank.sqlite3"
    agent = make_agent(db_path)
    before = agent.repo.get_account().balance

    response = say(agent, "Оплати 4200 за материалы")
    assert response.status == "needs_confirmation"
    action = response.pending_action
    draft = action.draft
    assert draft.counterparty.counterparty_id == "CP-003"
    assert draft.amount == Decimal("4200")
    assert "материал" in draft.purpose.lower()
    assert agent.repo.get_account().balance == before  # деньги ещё не списаны

    response = say(agent, "Да")
    assert response.status == "needs_confirmation" and "код" in response.message.lower()
    code = response.pending_action.sms_debug_code

    response = say(agent, code)
    assert response.status == "answer" and response.resolved_action.status == "confirmed"
    assert agent.repo.get_account().balance == before - Decimal("4200")

    # Платёж и новая операция сохранились в SQLite.
    reopened = UserBankRepository(1, "tester", db_path)
    assert reopened.get_account().balance == Decimal("20750")
    transactions = reopened.search_transactions()
    assert len(transactions) == 7
    assert transactions[0].counterparty_id == "CP-003"
    assert transactions[0].amount == Decimal("-4200")


def test_alfa_variants_work_on_user_repository(tmp_path):
    for index, phrase in enumerate(("Оплати альфе 2000",
                                    "Оплати ООО Альфа 2 000 за товары",
                                    "Заплати альфа 2к")):
        agent = make_agent(tmp_path / f"db{index}")
        response = say(agent, phrase)
        assert response.status == "needs_confirmation", (phrase, response.message)
        assert response.pending_action.draft.counterparty.counterparty_id == "CP-001"
        assert response.pending_action.draft.amount == Decimal("2000")


def test_new_low_balance_client_gets_clear_message(tmp_path):
    # Пользователь 5 закреплён за РУП «Минскэнерго» с остатком 110 BYN.
    repo = UserBankRepository(5, "low", tmp_path / "bank.sqlite3")
    assert repo.client_id == 2000000032
    assert repo.get_account().balance == Decimal("110")
    agent = BankAgent(FakeRouter(), repo, build_registry(), PendingStore(60),
                      Settings(_env_file=None, log_file="logs/test.jsonl"),
                      phone="+375291234567")

    response = say(agent, "Оплати Фобосу 5000")
    assert response.status == "needs_clarification"
    assert "не хватает" in response.message.lower()
    assert "Уменьшить сумму" in response.message
    assert response.pending_action is None
    assert repo.get_account().balance == Decimal("110")
