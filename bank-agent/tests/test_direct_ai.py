"""Контракты production AI-режима, без обращения к Ollama."""
import json
from types import SimpleNamespace as NS

from backend.agent.core import BankAgent
from backend.agent.pending import PendingStore
from backend.agent.tools import build_registry
from backend.bank.mock_repository import MockBankRepository
from backend.config import Settings
from backend.schemas import ChatRequest


def message(content=None, name=None, args=None):
    calls = None if name is None else [NS(
        id="call-1", type="function",
        function=NS(name=name, arguments=json.dumps(args or {})),
    )]
    return NS(content=content, tool_calls=calls)


class DirectRouter:
    ai_first = True

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def understand(self, *_):
        raise AssertionError("Лишний вызов understand")

    classify = formalize = understand

    def orchestrate(self, messages, tools, **kwargs):
        self.seen.append((messages, tools, kwargs))
        return self.script.pop(0), "local"


def agent(*script):
    settings = Settings(_env_file=None, log_file="logs/test.jsonl", sms_debug=True)
    router = DirectRouter(script)
    return BankAgent(router, MockBankRepository(client_id=2000000020),
                     build_registry(), PendingStore(600), settings, phone="+375291234567")


def say(a, text):
    return a.handle_chat(ChatRequest(session_id="direct", message=text))


def names(tools):
    return {tool["function"]["name"] for tool in tools}


def test_greetings_always_use_neural_reply_without_tools():
    a = agent(message("Здравствуйте!"), message("Рад помочь!"), message("Привет снова!"))
    assert say(a, "Привет").message == "Здравствуйте!"
    assert say(a, "Спасибо!").message == "Рад помочь!"
    assert say(a, "Привет").message == "Привет снова!"
    for _, tools, kwargs in a.router.seen:
        assert not tools and not kwargs["require_tool"]


def test_balance_is_grounded_and_neural_final_has_system_prompt():
    a = agent(message("На счёте 24 950 BYN."))
    r = say(a, "Покажи баланс")
    assert r.status == "answer" and r.message == "На счёте 24 950 BYN."
    final = a.router.seen[0]
    assert not final[1] and final[2]["final_response"]
    assert final[2]["local_messages"][0]["role"] == "system"
    assert "24950" in final[2]["local_messages"][1]["content"]


def test_direct_ai_surfaces_partial_bank_error_with_operation_context():
    settings = Settings(_env_file=None, log_file="logs/test.jsonl")
    a = BankAgent(
        DirectRouter([]),
        MockBankRepository(client_id=2000000020, outage=True, outage_operation="get_account"),
        build_registry(), PendingStore(600), settings,
    )

    response = say(a, "Покажи баланс")

    assert response.status == "error"
    assert "получить баланс" in response.message
    assert "500" in response.message
    assert not a.router.seen


def test_read_fallback_does_not_add_orphan_tool_message():
    a = agent(message("Сейчас проверю."), message("Баланс 24 950 BYN."))
    r = say(a, "Покажи баланс")
    assert r.status == "answer"
    assert len(a.router.seen) == 2
    assert any(s.kind == "tool_call" and s.title == "get_balance" for s in r.steps)
    assert not any(m["role"] == "tool" for m in a.sessions["direct"])


def test_counterparty_lookup_never_uses_hallucinated_model_answer():
    a = agent(
        message(name="find_counterparty", args={"query": "2000000104"}),
        message("Я нашёл ООО ЛТКМНТ с УНП 2000000104."),
    )

    response = say(a, "УНП 2000000104")

    assert response.status == "answer"
    assert "не нашёл" in response.message.lower()
    assert "лткмгнт" not in response.message.lower()


def test_counterparty_lookup_repairs_missing_tool_call_from_model():
    a = agent(message("Я нашёл ООО ЛТКМНТ с УНП 2000000104."),
              message("Можно продолжить?"))

    response = say(a, "УНП 2000000104")

    assert response.status == "answer"
    assert "не нашёл" in response.message.lower()
    assert any(step.title == "find_counterparty" and step.ok for step in response.steps)


def test_forecast_final_keeps_full_token_budget_and_source_data():
    a = agent(message(name="forecast_finances", args={"days": 10, "history_days": 30}), message("Прогноз на 10 дней."))
    r = say(a, "Прогноз на 10 дней")
    assert r.status == "answer"
    _, tools, kwargs = a.router.seen[-1]
    assert not tools and not kwargs["final_response"]
    assert "projected_balance" in kwargs["local_messages"][1]["content"]
    assert "assumptions" in kwargs["local_messages"][1]["content"]


def test_forecast_with_word_balance_does_not_route_to_current_balance():
    a = agent(message("Прогноз рассчитан."))
    r = say(a, "Спрогнозируй остаток на ближайшие 10 дней")
    assert r.status == "answer"
    assert not a.router.seen[0][1]
    assert "projected_balance" in a.router.seen[0][2]["local_messages"][1]["content"]


def test_compact_payment_keeps_previous_tool_results():
    a = agent(
        message(name="find_counterparty", args={"query": "Альфа"}),
        message(name="check_funds", args={"amount": 5}),
        message(name="prepare_payment", args={"counterparty_id": "CP-001", "amount": 5,
                                              "purpose": "Оплата за товары"}),
    )
    r = say(a, "Переведи Альфе 5 BYN за товары")
    assert r.status == "needs_confirmation"
    assert len(a.router.seen) == 3
    messages, tools, kwargs = a.router.seen[-1]
    assert sum(m["role"] == "tool" for m in messages) == 2
    assert "CP-001" in json.dumps(messages, ensure_ascii=False)
    assert names(tools) == {"find_counterparty", "check_funds", "prepare_payment", "ask_clarification"}
    assert kwargs["local_messages"] == messages


def test_payment_recovery_continues_after_model_stops_between_tools():
    a = agent(
        message(name="find_counterparty", args={"query": "Альфе"}),
        message("Нашёл получателя. Подтвердите его."),
    )
    r = say(a, "Переведи Альфе 5 BYN за товары")
    assert r.status == "needs_confirmation"
    assert r.pending_action and not r.pending_action.sms_required
    assert any(step.title == "check_funds" for step in r.steps)
    assert any(step.title == "prepare_payment" for step in r.steps)
    assert not any("execute_payment" in step.title for step in r.steps)


def test_payment_recovery_uses_the_model_found_counterparty():
    a = agent(
        message(name="find_counterparty", args={"query": "Альфе"}),
        message("Нашёл получателя. Подтвердите его."),
    )
    r = say(a, "Переведи Альфе 5 BYN за товары")
    assert r.status == "needs_clarification" or r.status == "needs_confirmation"
    if r.status == "needs_confirmation":
        assert r.pending_action.draft.counterparty.counterparty_id == "CP-001"


def test_payment_retains_tools_after_each_step_and_requires_sms():
    a = agent(
        message(name="find_counterparty", args={"query": "Альфа"}),
        message(name="check_funds", args={"amount": 5000}),
        message(name="prepare_payment", args={"counterparty_id": "CP-001", "amount": 5000,
                                              "purpose": "Оплата за товары"}),
    )
    before = a.repo.get_account().balance
    r = say(a, "Перекинь Альфе пять тысяч за товары")
    assert r.status == "needs_confirmation"
    assert r.pending_action and not r.pending_action.sms_required
    assert a.repo.get_account().balance == before
    for messages, tools, kwargs in a.router.seen:
        assert "prepare_payment" in names(tools)
        assert "execute_payment" not in names(tools)
        assert not kwargs["final_response"]
    sms = a.confirm(r.pending_action.action_id, True)
    assert sms.status == "awaiting_sms"
    assert a.repo.get_account().balance == before
    result = a.confirm(r.pending_action.action_id, True, sms.sms_debug_code)
    assert result.status == "confirmed"
    assert a.repo.get_account().balance == before - 5000
    assert a.confirm(r.pending_action.action_id, True, sms.sms_debug_code).status == "confirmed"
    assert a.repo.get_account().balance == before - 5000


def test_neural_clarification_for_incomplete_payment_is_allowed():
    a = agent(message("Кому и какую сумму перевести?"))
    r = say(a, "Подготовь платёж")
    assert r.status == "needs_clarification" and "сумму" in r.message
    assert not r.pending_action
    assert not a.router.seen


def test_incomplete_payment_draft_does_not_wait_for_local_model():
    a = agent()
    r = say(a, "Подготовь черновик нового платежа")
    assert r.status == "needs_clarification"
    assert "кому" in r.message.lower()
    assert not a.router.seen


def test_incomplete_payment_with_recipient_does_not_wait_for_local_model():
    a = agent()
    r = say(a, "Подготовь платёж Альфе")
    assert r.status == "needs_clarification"
    assert "сумм" in r.message.lower()
    assert not a.router.seen


def test_missing_data_is_not_accepted_as_success():
    a = agent(message("Готово, средства получены."))
    before = a.repo.get_account().balance
    r = say(a, "Пополни мой счёт")
    assert r.status == "error"
    assert a.repo.get_account().balance == before
    assert a.sessions["direct"] == []


def test_repeated_interim_reply_is_not_reported_as_answer():
    a = agent(message(name="get_balance"), message("Подожди, проверяю."), message("Подождите."))
    r = say(a, "Баланс")
    assert r.status == "error"
    assert a.sessions["direct"] == []
