"""Контракт совместимости локальной модели с tool calling."""
import json
from types import SimpleNamespace

import openai

from backend.config import Settings
from backend.llm.router import ModelRouter, _clean_rewrite, repair_local_tool_call


def _call(message):
    assert message is not None
    assert len(message.tool_calls) == 1
    return message.tool_calls[0]


def test_repair_local_json_tool_call_and_alias():
    message = repair_local_tool_call(
        '<tool_call>{"name":"getBalance","arguments":{}}</tool_call>'
    )
    call = _call(message)
    assert call.function.name == "get_balance"
    assert json.loads(call.function.arguments) == {}


def test_repair_local_function_call_with_arguments():
    message = repair_local_tool_call(
        'functions.searchTransactions({"direction":"out","text_query":"Альфа"})'
    )
    call = _call(message)
    assert call.function.name == "search_transactions"
    assert json.loads(call.function.arguments) == {
        "direction": "out",
        "text_query": "Альфа",
    }


def test_repair_rejects_unknown_or_malformed_calls():
    assert repair_local_tool_call('{"name":"delete_account","arguments":{}}') is None
    assert repair_local_tool_call("getBalance(not-json)") is None
    assert repair_local_tool_call("Обычный текст без вызова инструмента") is None


def _settings(**overrides):
    return Settings(_env_file=None, log_file="logs/test.jsonl", **overrides)


def test_local_only_router_does_not_crash_without_external_key():
    for priority in ("external_first", "local_first"):
        router = ModelRouter(_settings(external_api_key="", enable_local_fallback=True,
                                       model_priority=priority))
        assert [label for label, _, _ in router.candidates()] == ["local"]
        assert router.primary_label() == "local"


def test_local_first_puts_local_before_external():
    router = ModelRouter(_settings(external_api_key="test-key", enable_external_model=True,
                                       enable_local_fallback=True,
                                       model_priority="local_first"))
    assert [label for label, _, _ in router.candidates()] == ["local", "external"]


def test_external_key_alone_never_enables_external_provider():
    router = ModelRouter(_settings(external_api_key="accidentally-present"))
    assert [label for label, _, _ in router.candidates()] == ["local"]


def test_clean_rewrite_strips_fence_and_prefix():
    assert _clean_rewrite('```\nФормализованный запрос: Покажи остаток.\n```') == "Покажи остаток."


def test_formalize_returns_cleaned_model_text(monkeypatch):
    router = ModelRouter(_settings())
    monkeypatch.setattr(
        router, "_call",
        lambda *args, **kwargs: SimpleNamespace(content="Покажи текущий остаток на счёте."),
    )
    assert router.formalize("скинь сколько денег") == "Покажи текущий остаток на счёте."


def test_formalize_falls_back_to_original_on_error(monkeypatch):
    router = ModelRouter(_settings())

    def fail(*args, **kwargs):
        raise openai.OpenAIError("boom")

    monkeypatch.setattr(router, "_call", fail)
    assert router.formalize("скинь сколько денег") == "скинь сколько денег"
