"""Смоук-тест без реальных LLM: подменяем router скриптованными ответами.

Данные — реальный клиент VADAROD 2000000020 (ИП Васин), остаток 24 950 BYN.
"""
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


def make(script, repo=None):
    settings = Settings(_env_file=None, log_file="logs/test.jsonl")
    return BankAgent(FakeRouter(script), repo or MockBankRepository(), build_registry(), PendingStore(60),
                     settings, phone="+375291234567")


def test_payment_requires_confirmation_then_executes():
    agent = make([
        Msg(calls=[tc("1", "find_counterparty", {"query": "Альфа"})]),
        Msg(calls=[tc("2", "prepare_payment", {"counterparty_id": "CP-001", "amount": 5000,
                                               "purpose": "Оплата по договору"})]),
    ])
    before = agent.repo.get_account().balance
    assert before == 24950

    response = agent.handle_chat(ChatRequest(session_id="t", message="Подготовь платёж Альфе на 5000"))
    assert response.status == "needs_confirmation" and response.pending_action
    assert response.pending_action.draft.counterparty.name == "ООО Альфа"
    assert response.pending_action.sms_required and response.pending_action.phone_masked
    assert agent.repo.get_account().balance == before  # деньги НЕ списаны

    code = response.pending_action.sms_debug_code
    assert code and len(code) == 6
    confirmed = agent.confirm(response.pending_action.action_id, True, code)
    assert confirmed.status == "confirmed" and agent.repo.get_account().balance == before - 5000
    assert agent.confirm(response.pending_action.action_id, True).status == "confirmed"  # повтор не списывает дважды
    assert agent.repo.get_account().balance == before - 5000


def test_clarification_and_insufficient_funds():
    agent = make([
        Msg(calls=[tc("1", "find_counterparty", {"query": "Альфа"})]),
        Msg(calls=[tc("2", "ask_clarification", {"question": "Какого контрагента вы имеете в виду?",
                                                 "options": ["CP-001", "CP-002"]})]),
    ])
    response = agent.handle_chat(ChatRequest(session_id="t2", message="Подготовь платёж Альфе на 10000"))
    assert response.status == "needs_clarification"
    assert "уточн" in response.message.lower() or "контрагент" in response.message.lower()

    agent = make([
        Msg(calls=[tc("1", "prepare_payment", {"counterparty_id": "CP-001", "amount": 900000,
                                               "purpose": "Тест платежа"})]),
        Msg(content="Не хватает средств."),
    ])
    assert agent.handle_chat(ChatRequest(session_id="t3", message="x")).status == "answer"


def test_bank_outage_handled():
    settings = Settings(_env_file=None, log_file="logs/test.jsonl")
    agent = BankAgent(FakeRouter([]), MockBankRepository(outage=True), build_registry(), PendingStore(60), settings)
    response = agent.handle_chat(ChatRequest(session_id="t4", message="баланс"))
    assert response.status == "error" and "недоступ" in response.message.lower()
