"""Контракты production AI-режима, без обращения к Ollama."""
import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace as NS

from backend.agent.core import BankAgent
from backend.agent.pending import PendingStore
from backend.agent.tools import build_registry
from backend.bank.mock_repository import MockBankRepository
from backend.bank.models import Counterparty, Transaction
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
    settings = Settings(_env_file=None, log_file="logs/test.jsonl")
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
    a = agent(message(name="get_balance"), message("На счёте 24 950 BYN."))
    r = say(a, "Покажи баланс")
    assert r.status == "answer" and r.message == "На счёте 24 950 BYN."
    first, final = a.router.seen
    assert names(first[1]) == {"get_balance"}
    assert first[2]["require_tool"]
    assert not final[1] and final[2]["final_response"]
    assert final[2]["local_messages"][0]["role"] == "system"
    assert "24950" in final[2]["local_messages"][1]["content"]


def test_read_fallback_does_not_add_orphan_tool_message():
    a = agent(message("Сейчас проверю."), message("Баланс 24 950 BYN."))
    r = say(a, "Покажи баланс")
    assert r.status == "answer"
    assert len(a.router.seen) == 2
    assert any(s.kind == "tool_call" and s.title == "get_balance" for s in r.steps)
    assert not any(m["role"] == "tool" for m in a.sessions["direct"])


def test_forecast_final_keeps_full_token_budget_and_source_data():
    a = agent(message(name="forecast_finances", args={"days": 10, "history_days": 30}), message("Прогноз на 10 дней."))
    r = say(a, "Прогноз на 10 дней")
    assert r.status == "answer"
    _, tools, kwargs = a.router.seen[-1]
    assert not tools and not kwargs["final_response"]
    assert "projected_balance" in kwargs["local_messages"][1]["content"]
    assert "assumptions" in kwargs["local_messages"][1]["content"]


def test_forecast_with_word_balance_does_not_route_to_current_balance():
    a = agent(message(name="forecast_finances", args={"days": 10}), message("Прогноз рассчитан."))
    r = say(a, "Спрогнозируй остаток на ближайшие 10 дней")
    assert r.status == "answer"
    assert names(a.router.seen[0][1]) == {"forecast_finances"}
    assert not a.router.seen[-1][1]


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
    assert r.status == "answer" and "сумму" in r.message
    assert not r.pending_action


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


def _add_ambiguous_counterparties(a):
    a.repo._counterparties += [
        Counterparty(counterparty_id="X1", name="ООО Ромашка", inn="111111111",
                     account_number="BY01", bik="BPSBBY2X"),
        Counterparty(counterparty_id="X2", name="ИП Ромашка", inn="222222222",
                     account_number="BY02", bik="BPSBBY2X"),
    ]
    a.repo._transactions += [
        Transaction(tx_id="x1", date=date(2026, 11, 10), amount=Decimal("-100"),
                    counterparty_id="X1", counterparty_name="ООО Ромашка", purpose="Тест 1"),
        Transaction(tx_id="x2", date=date(2026, 11, 11), amount=Decimal("-200"),
                    counterparty_id="X2", counterparty_name="ИП Ромашка", purpose="Тест 2"),
    ]


def test_direct_ambiguous_payment_asks_clarification_without_extra_model_call():
    a = agent(message(name="find_counterparty", args={"query": "Ромашка"}))
    _add_ambiguous_counterparties(a)
    r = say(a, "Переведи Ромашке 5000")
    assert r.status == "needs_clarification"
    assert "ООО Ромашка" in r.message and "ИП Ромашка" in r.message
    assert r.pending_action is None
    assert len(a.router.seen) == 1
    r = say(a, "1")
    assert r.status == "needs_confirmation"
    assert r.pending_action.draft.counterparty.counterparty_id == "X1"
    assert r.pending_action.draft.amount == 5000


def test_direct_insufficient_funds_offers_alternatives_without_draft():
    a = agent(
        message(name="find_counterparty", args={"query": "Альфа"}),
        message(name="check_funds", args={"amount": 900000}),
    )
    before = a.repo.get_account().balance
    r = say(a, "Переведи Альфе 900000")
    assert r.status == "needs_clarification"
    assert "не хватает" in r.message and r.pending_action is None
    for option in ("Уменьшить сумму", "Проверить ожидаемые поступления",
                   "Показать последние расходы", "Подготовить платёж без исполнения"):
        assert option in r.message
    assert a.repo.get_account().balance == before
    assert len(a.router.seen) == 2


def test_direct_prepare_payment_insufficient_funds_does_not_create_draft():
    a = agent(message(name="prepare_payment", args={
        "counterparty_id": "CP-001", "amount": 900000, "purpose": "Тест платежа",
    }))
    before = a.repo.get_account().balance
    r = say(a, "Переведи Альфе 900000")
    assert r.status == "needs_clarification"
    assert "не хватает" in r.message and r.pending_action is None
    assert a.repo.get_account().balance == before
    assert not any(step.title == "execute_payment" for step in r.steps)


def test_direct_ambiguous_operations_ask_one_question_then_filter():
    a = agent(message(name="search_transactions", args={"counterparty_query": "Ромашка"}))
    _add_ambiguous_counterparties(a)
    r = say(a, "Покажи операции с Ромашкой")
    assert r.status == "needs_clarification"
    assert "ООО Ромашка" in r.message and "ИП Ромашка" in r.message
    assert "100,00" not in r.message and "200,00" not in r.message
    r = say(a, "1")
    assert r.status == "answer"
    assert "ООО Ромашка" in r.message and "100,00 BYN" in r.message
    assert "ИП Ромашка" not in r.message and "200,00" not in r.message


def test_direct_unknown_counterparty_operations_offer_alternatives():
    a = agent(message(name="search_transactions", args={"counterparty_query": "Неизвестный"}))
    r = say(a, "Покажи операции с Неизвестным")
    assert r.status == "answer" and "не найден" in r.message
    assert "УНП" in r.message and "по назначению" in r.message
    assert "всех контрагентов" in r.message


def test_direct_counterparty_list_answered_without_model():
    a = agent()
    r = say(a, "Покажи всех контрагентов")
    assert r.status == "answer"
    assert "ООО Альфа" in r.message and "200000101" in r.message
    assert a.router.seen == []


def test_direct_alias_tool_names_and_args_are_intercepted():
    a = agent(message(name="findCounterparty", args={"name": "Ромашка"}))
    _add_ambiguous_counterparties(a)
    r = say(a, "Переведи Ромашке 5000")
    assert r.status == "needs_clarification"
    assert "ООО Ромашка" in r.message and "ИП Ромашка" in r.message
    assert r.pending_action is None


def test_direct_shortfall_resolves_recipient_when_check_funds_called_first():
    a = agent(message(name="check_funds", args={"amount": 900000}))
    r = say(a, "Переведи Альфе 900000")
    assert r.status == "needs_clarification" and "не хватает" in r.message
    r = say(a, "4")
    assert r.status == "answer"
    assert "ООО Альфа" in r.message
    assert r.pending_action is None
