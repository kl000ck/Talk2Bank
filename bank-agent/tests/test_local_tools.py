"""Контракт совместимости локальной модели с tool calling."""
import json

from backend.llm.router import repair_local_tool_call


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
