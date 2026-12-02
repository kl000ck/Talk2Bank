"""Канонические имена инструментов и алиасы.

Небольшие локальные модели часто называют инструменты иначе: `getBalance`,
`searchTransactions`, `get_account`, `statement`. Здесь всё приводится к именам
реестра, чтобы и native tool calling, и восстановленные псевдо-вызовы работали
одинаково.
"""
from __future__ import annotations

import re

CANONICAL_TOOLS = (
    "get_balance",
    "search_transactions",
    "find_counterparty",
    "list_counterparties",
    "check_funds",
    "forecast_finances",
    "prepare_payment",
    "ask_clarification",
)

# Ключ — имя без разделителей и в нижнем регистре (см. _key).
_ALIASES: dict[str, str] = {
    # get_balance
    "getbalance": "get_balance",
    "balance": "get_balance",
    "getaccountbalance": "get_balance",
    "accountbalance": "get_balance",
    "getbalanceinfo": "get_balance",
    "balanceinfo": "get_balance",
    "getaccount": "get_balance",
    "account": "get_balance",
    "mybalance": "get_balance",
    "currentbalance": "get_balance",
    "showbalance": "get_balance",
    "accountinfo": "get_balance",
    # search_transactions
    "searchtransactions": "search_transactions",
    "transactions": "search_transactions",
    "gettransactions": "search_transactions",
    "listtransactions": "search_transactions",
    "transactionsearch": "search_transactions",
    "searchoperations": "search_transactions",
    "operations": "search_transactions",
    "getoperations": "search_transactions",
    "listoperations": "search_transactions",
    "statement": "search_transactions",
    "getstatement": "search_transactions",
    "bankstatement": "search_transactions",
    "transactionhistory": "search_transactions",
    "gethistory": "search_transactions",
    "history": "search_transactions",
    "payments": "search_transactions",
    "getpayments": "search_transactions",
    # find_counterparty
    "findcounterparty": "find_counterparty",
    "searchcounterparty": "find_counterparty",
    "getcounterparty": "find_counterparty",
    "counterparty": "find_counterparty",
    "findrecipient": "find_counterparty",
    "resolvecounterparty": "find_counterparty",
    "searchcontractor": "find_counterparty",
    # list_counterparties
    "listcounterparties": "list_counterparties",
    "allcounterparties": "list_counterparties",
    "counterparties": "list_counterparties",
    "listcontractors": "list_counterparties",
    "showcounterparties": "list_counterparties",
    # check_funds
    "checkfunds": "check_funds",
    "fundscheck": "check_funds",
    "checkbalance": "check_funds",
    "verifyfunds": "check_funds",
    "checkavailablefunds": "check_funds",
    # forecast_finances
    "forecastfinances": "forecast_finances",
    "financialforecast": "forecast_finances",
    # prepare_payment
    "preparepayment": "prepare_payment",
    "createpayment": "prepare_payment",
    "makepayment": "prepare_payment",
    "payment": "prepare_payment",
    "preparepaymentdraft": "prepare_payment",
    "initiatepayment": "prepare_payment",
    "createpaymentdraft": "prepare_payment",
    # ask_clarification
    "askclarification": "ask_clarification",
    "clarify": "ask_clarification",
    "askquestion": "ask_clarification",
    "clarification": "ask_clarification",
    "requestclarification": "ask_clarification",
}

_CANONICAL_KEYS = {name.replace("_", ""): name for name in CANONICAL_TOOLS}


def _key(name: str) -> str:
    value = (name or "").strip().strip("`'\"")
    if not value:
        return ""
    value = value.split(".")[-1]  # functions.get_balance → get_balance
    value = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", value)  # getBalance → get_Balance
    value = re.sub(r"[^0-9A-Za-z_]+", "", value).lower()
    for prefix in ("tool", "function", "call"):
        if value.startswith(prefix) and len(value) > len(prefix):
            value = value[len(prefix):]
    for suffix in ("tool", "function", "call"):
        if value.endswith(suffix) and len(value) > len(suffix):
            value = value[: -len(suffix)]
    # Таблицы канонических имён и алиасов используют ключи без разделителей:
    # getBalance, get_balance и functions.get_balance должны совпадать.
    return value.replace("_", "")


def normalize_tool_name(name: str) -> str | None:
    """Вернуть каноническое имя инструмента или None."""
    key = _key(name)
    if not key:
        return None
    return _CANONICAL_KEYS.get(key) or _ALIASES.get(key)


_COMMON_ARGS = {
    "datefrom": "date_from", "dateto": "date_to",
    "fromdate": "date_from", "todate": "date_to",
    "startdate": "date_from", "enddate": "date_to",
    "start": "date_from", "end": "date_to", "from": "date_from", "to": "date_to",
    "counterpartyid": "counterparty_id", "cp": "counterparty_id", "cpid": "counterparty_id",
    "recipientid": "counterparty_id", "recipient": "counterparty_id",
    "purpose": "purpose", "description": "purpose", "comment": "purpose",
    "sum": "amount", "value": "amount",
}

_TOOL_ARG_ALIASES: dict[str, dict[str, str]] = {
    "get_balance": {},
    "search_transactions": {
        "counterparty": "counterparty_query", "counterpartyname": "counterparty_query",
        "counterpartyquery": "counterparty_query", "contractor": "counterparty_query",
        "query": "text_query", "text": "text_query", "textquery": "text_query",
        "purposequery": "text_query", "keyword": "text_query",
        "minamount": "min_amount", "maxamount": "max_amount",
        "type": "direction", "flow": "direction",
    },
    "find_counterparty": {
        "name": "query", "counterparty": "query", "counterpartyname": "query",
        "counterpartyquery": "query", "inn": "query", "unp": "query",
        "recipient": "query", "contractor": "query",
    },
    "list_counterparties": {},
    "check_funds": {},
    "prepare_payment": {
        "counterpartyname": "counterparty_id", "purposeofpayment": "purpose",
    },
    "ask_clarification": {
        "text": "question", "message": "question", "choices": "options", "variants": "options",
    },
}

_DIRECTIONS = {
    "in": "in", "incoming": "in", "income": "in", "credit": "in", "receipt": "in",
    "поступление": "in", "поступления": "in", "доход": "in", "приход": "in",
    "out": "out", "outgoing": "out", "expense": "out", "spending": "out", "debit": "out",
    "списание": "out", "списания": "out", "расход": "out", "расходы": "out",
    "any": "any", "all": "any", "both": "any", "любое": "any", "все": "any",
}
_DATE_RE = re.compile(r"^(\d{1,2})[./](\d{1,2})[./](\d{4})$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_NUMBER_ARGS = {"amount", "min_amount", "max_amount"}


def _snake_key(key: str) -> str:
    key = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key.strip())
    return re.sub(r"[^0-9A-Za-z_]+", "_", key).strip("_").lower()


def _normalize_date(value):
    if not isinstance(value, str):
        return value
    match = _DATE_RE.fullmatch(value.strip())
    if match:
        day, month, year = match.groups()
        return f"{year}-{int(month):02d}-{int(day):02d}"
    match = _ISO_DATE_RE.fullmatch(value.strip())
    if match:
        year, month, day = match.groups()
        return f"{year}-{int(month):02d}-{int(day):02d}"
    return value


def _normalize_number(value):
    if isinstance(value, str):
        return value.replace(" ", "").replace("\u00a0", "").replace(",", ".")
    return value


def normalize_tool_args(name: str, args: dict) -> dict:
    """Привести аргументы локальной модели к схеме инструмента.

    Понимает camelCase, русские значения направления, даты DD.MM.YYYY и суммы
    с запятой/пробелами. Лишние ключи остаются — Pydantic их игнорирует.
    """
    if not isinstance(args, dict):
        return {}
    aliases = {**_COMMON_ARGS, **_TOOL_ARG_ALIASES.get(name, {})}
    out: dict = {}
    for raw_key, value in args.items():
        key = aliases.get(_snake_key(raw_key), _snake_key(raw_key))
        if key in ("date_from", "date_to"):
            value = _normalize_date(value)
        elif key in _NUMBER_ARGS:
            value = _normalize_number(value)
        elif key == "direction" and isinstance(value, str):
            value = _DIRECTIONS.get(value.strip().lower(), value.strip().lower())
        out[key] = value
    return out
