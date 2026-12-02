"""Смоук-тест без внешних LLM: подменяем router скриптованными ответами.

Данные — синтетический профиль VADAROD 2000000020 (ИП Васин), остаток 24 950 BYN.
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
    def __init__(self, script, formal=None):
        self.script = list(script)
        self.formal = formal
        self.seen = []

    def classify(self, _): return IntentResult(intent="payment")

    def formalize(self, text):
        return self.formal or text

    def orchestrate(self, messages, tools=None, **kwargs):
        self.seen.append(messages)
        return self.script.pop(0), "external"


def make(script, repo=None, formal=None, **overrides):
    overrides.setdefault("sms_debug", True)
    settings = Settings(_env_file=None, log_file="logs/test.jsonl", **overrides)
    return BankAgent(FakeRouter(script, formal), repo or MockBankRepository(), build_registry(), PendingStore(60),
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
    assert not response.pending_action.sms_required and response.pending_action.phone_masked is None
    assert agent.repo.get_account().balance == before  # деньги НЕ списаны

    sms = agent.confirm(response.pending_action.action_id, True)
    assert sms.status == "awaiting_sms" and sms.phone_masked
    code = sms.sms_debug_code
    assert code and len(code) == 6
    confirmed = agent.confirm(response.pending_action.action_id, True, code)
    assert confirmed.status == "confirmed" and agent.repo.get_account().balance == before - 5000
    assert agent.confirm(response.pending_action.action_id, True, code).status == "confirmed"  # повтор не списывает дважды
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
    settings = Settings(_env_file=None, log_file="logs/test.jsonl", sms_debug=True)
    agent = BankAgent(FakeRouter([]), MockBankRepository(outage=True), build_registry(), PendingStore(60), settings)
    response = agent.handle_chat(ChatRequest(session_id="t4", message="баланс"))
    assert response.status == "error" and "недоступ" in response.message.lower()


def test_partial_bank_outage_identifies_failed_operation_and_keeps_other_reads():
    settings = Settings(_env_file=None, log_file="logs/test.jsonl", sms_debug=True)
    repo = MockBankRepository(outage=True, outage_operation="search_transactions")
    agent = BankAgent(FakeRouter([]), repo, build_registry(), PendingStore(60), settings)

    balance = agent.handle_chat(ChatRequest(session_id="partial-balance", message="баланс"))
    operations = agent.handle_chat(ChatRequest(session_id="partial-operations", message="покажи операции"))

    assert balance.status == "answer"
    assert operations.status == "error"
    assert "получить операции" in operations.message
    assert "500" in operations.message
    assert "деньги не изменены" in operations.message.lower()


def test_chat_request_log_contains_length_not_user_text(monkeypatch):
    events = []
    monkeypatch.setattr("backend.agent.core.log_event", lambda event, **fields: events.append((event, fields)))
    agent = make([])

    agent.handle_chat(ChatRequest(session_id="safe-log", message="баланс с конфиденциальной пометкой"))

    request_events = [fields for event, fields in events if event == "chat_request"]
    assert request_events == [{"message_length": len("баланс с конфиденциальной пометкой")}]


def test_formalized_query_is_used_for_llm_analysis():
    formal = "Подготовь аналитику расходных операций за ноябрь 2026 года."
    agent = make([Msg(content="Готово.")], formal=formal)
    response = agent.handle_chat(
        ChatRequest(session_id="t5", message="Сделай аналитику расходов за ноябрь 2026")
    )
    assert response.status == "answer"
    assert agent.router.seen[-1][-1]["content"] == formal
    normalize = [step for step in response.steps if step.kind == "normalize"]
    assert normalize and normalize[0].detail["formal"] == formal


def test_query_rewrite_can_be_disabled():
    original = "Сделай аналитику расходов за ноябрь 2026"
    agent = make([Msg(content="Готово.")], formal="Другой текст", query_rewrite=False)
    response = agent.handle_chat(ChatRequest(session_id="t6", message=original))
    assert response.status == "answer"
    assert agent.router.seen[-1][-1]["content"] == original
    assert not [step for step in response.steps if step.kind == "normalize"]
