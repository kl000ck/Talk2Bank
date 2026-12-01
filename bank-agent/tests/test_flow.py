"""Смоук-тест без реальных LLM: подменяем router скриптованными ответами."""
import json
from types import SimpleNamespace as NS

from backend.agent.core import BankAgent
from backend.agent.pending import PendingStore
from backend.agent.tools import build_registry
from backend.bank.mock_repository import MockBankRepository
from backend.config import Settings
from backend.llm.router import IntentResult
from backend.schemas import ChatRequest


def tc(i, name, args):
    return NS(id=i, function=NS(name=name, arguments=json.dumps(args)))


class Msg:
    def __init__(self, content=None, calls=None):
        self.content, self.tool_calls = content, calls



class FakeRouter:
    def __init__(self, script): self.script = list(script)
    def classify(self, _): return IntentResult(intent="payment")
    def orchestrate(self, *_): return self.script.pop(0), "external"


def make(script):
    s = Settings(_env_file=None, log_file="logs/test.jsonl")
    return BankAgent(FakeRouter(script), MockBankRepository(), build_registry(), PendingStore(60), s,
                     phone="+79001234567")


def test_payment_requires_confirmation_then_executes():
    a = make([Msg(calls=[tc("1", "find_counterparty", {"query": "ТехноСнаб"})]),
              Msg(calls=[tc("2", "prepare_payment", {"counterparty_id": "cp_004", "amount": 50000, "purpose": "Оплата счёта"})])])
    before = a.repo.get_account().balance
    r = a.handle_chat(ChatRequest(session_id="t", message="Подготовь платёж для ТехноСнаб на 50000"))
    assert r.status == "needs_confirmation" and r.pending_action
    assert r.pending_action.sms_required and r.pending_action.phone_masked
    assert a.repo.get_account().balance == before  # деньги НЕ списаны
    code = r.pending_action.sms_debug_code
    assert code and len(code) == 6
    c = a.confirm(r.pending_action.action_id, True, code)
    assert c.status == "confirmed" and a.repo.get_account().balance == before - 50000
    assert a.confirm(r.pending_action.action_id, True).status == "confirmed"  # повтор не списывает дважды
    assert a.repo.get_account().balance == before - 50000


def test_ambiguity_and_insufficient_funds():
    a = make([Msg(calls=[tc("1", "find_counterparty", {"query": "Ромашка"})]),
              Msg(calls=[tc("2", "ask_clarification", {"question": "Какую Ромашку?", "options": ["cp_001", "cp_002"]})])])
    assert a.handle_chat(ChatRequest(session_id="t2", message="Подготовь платёж Ромашке на 10000")).status == "needs_clarification"
    a = make([Msg(calls=[tc("1", "prepare_payment", {"counterparty_id": "cp_001", "amount": 900000, "purpose": "Тест платежа"})]),
              Msg(content="Не хватает средств.")])
    assert a.handle_chat(ChatRequest(session_id="t3", message="x")).status == "answer"


def test_bank_outage_handled():
    s = Settings(_env_file=None, log_file="logs/test.jsonl")
    a = BankAgent(FakeRouter([Msg(calls=[tc("1", "get_balance", {})]), Msg(content="Банк недоступен.")]),
                  MockBankRepository(outage=True), build_registry(), PendingStore(60), s)
    assert a.handle_chat(ChatRequest(session_id="t4", message="баланс")).status == "answer"
