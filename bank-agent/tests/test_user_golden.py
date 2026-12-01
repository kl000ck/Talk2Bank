"""Те же golden-кейсы на РЕАЛЬНОМ хранилище приложения (UserBankRepository, SQLite):
именно оно подключено в backend/main.py, поэтому нечёткий поиск обязан работать и там."""
import sqlite3
from datetime import date, timedelta

from backend.agent.core import BankAgent
from backend.agent.pending import PendingStore
from backend.agent.tools import build_registry
from backend.bank.user_repository import UserBankRepository
from backend.config import Settings
from backend.schemas import ChatRequest
from tests.test_golden import FakeRouter


def make_agent(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo = UserBankRepository(1, "tester", tmp_path / "bank.sqlite3")
    d = lambda n: (date.today() - timedelta(days=n)).isoformat()  # noqa: E731
    with sqlite3.connect(repo.db_path) as db:
        db.execute("UPDATE bank_accounts SET balance = '385200.50' WHERE user_id = 1")
        for i, (days, amt, cp, name, purpose, cat) in enumerate([
            (9, "-60000", "cp_003", "ИП Иванов Алексей Андреевич", "Аренда офиса за месяц", "rent"),
            (5, "-45000", "cp_001", "ООО «Ромашка»", "Оплата по счёту №77 за материалы", "supplier"),
            (14, "-15500", "cp_002", "ООО «Ромашка-Опт»", "Оплата по счёту №31 за упаковку", "supplier")]):
            db.execute("INSERT INTO bank_transactions(user_id, tx_id, tx_date, amount, counterparty_id, "
                       "counterparty_name, purpose, category) VALUES (1,?,?,?,?,?,?,?)",
                       (f"t{i}", d(days), amt, cp, name, purpose, cat))
    s = Settings(_env_file=None, log_file="logs/test.jsonl")
    return BankAgent(FakeRouter(), repo, build_registry(), PendingStore(60), s, phone="+79001234567")


def say(a, text):
    return a.handle_chat(ChatRequest(session_id="u", message=text))


def test_romashka_cases_work_on_user_repository(tmp_path):
    for i, phrase in enumerate(("Оплати ромашке 20000", "Оплати ООО Ромашка 20000 за пенопласт", "Опдати ромашке 20к")):
        r = say(make_agent(tmp_path / f"db{i}"), phrase)
        assert r.status == "needs_confirmation", (phrase, r.message)
        assert r.pending_action.draft.counterparty.counterparty_id == "cp_001"


def test_rent_inferred_from_history_and_confirmed_by_text(tmp_path):
    a = make_agent(tmp_path)
    r = say(a, "Оплати 35400 за аренду")
    assert r.status == "needs_confirmation" and r.pending_action.draft.counterparty.counterparty_id == "cp_003"
    pending = r.pending_action
    r = say(a, "Да")
    assert r.status == "needs_confirmation" and "код" in r.message.lower()
    r = say(a, pending.sms_debug_code)
    assert r.resolved_action.status == "confirmed"
    assert a.repo.get_account().balance == 385200.50 - 35400


def test_new_user_with_zero_balance_gets_clear_message(tmp_path):
    repo = UserBankRepository(7, "new", tmp_path / "bank.sqlite3")
    a = BankAgent(FakeRouter(), repo, build_registry(), PendingStore(60),
                  Settings(_env_file=None, log_file="logs/test.jsonl"), phone="+79001234567")
    r = say(a, "Оплати ромашке 5000")
    assert r.status == "answer" and "не хватает" in r.message
