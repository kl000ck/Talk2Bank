"""Восстановление псевдо-вызовов инструментов.

Локальные модели (Ollama/qwen и др.) иногда не возвращают `tool_calls`, а пишут
вызов текстом:

    getBalance()
    search_transactions(date_from="2026-11-01", date_to="2026-11-30", direction="out")
    <tool_call>{"name": "search_transactions", "arguments": {...}}</tool_call>
    {"tool": "get_balance", "args": {}}

Модуль не исполняет инструменты. Он только нормализует имя, разбирает аргументы
(JSON, Python kwargs, одинарные кавычки) и возвращает найденные вызовы вместе с
позициями в тексте, чтобы агент мог безопасно повторить вызов и убрать мусор из
ответа.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable

from backend.agent.tool_names import normalize_tool_name

_TAG_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)
_FUNC_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_.]*)\s*\(")
_COLON_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_.]*)\s*[:=]\s*(?=\{|\")")
_JSON_DECODER = json.JSONDecoder()
_KV_RE = re.compile(
    r"""(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*"""
    r"""(?P<val>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|"""
    r"""True|False|None|true|false|null|-?\d+(?:\.\d+)?|\[[^\]]*\]|\{[^}]*\})"""
)


@dataclass(frozen=True)
class PseudoCall:
    name: str                       # каноническое имя, если известно
    arguments: dict[str, Any] | None
    raw: str
    start: int
    end: int
    known: bool = True


def _balanced(text: str, open_idx: int, opener: str = "(", closer: str = ")") -> tuple[str | None, int]:
    """Содержимое сбалансированной пары скобок и позиция после неё."""
    depth = 0
    quote: str | None = None
    escaped = False
    for idx in range(open_idx, len(text)):
        char = text[idx]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if quote:
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[open_idx + 1:idx], idx + 1
    return None, open_idx


def _try_json(value: str) -> Any:
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return None


def _try_literal(value: str) -> Any:
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError):
        return None


def _coerce_args(raw: Any, depth: int = 0) -> dict[str, Any] | None:
    """Разобрать аргументы из JSON, Python-kwargs, строки или готового dict."""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or depth > 2:
        return None
    value = raw.strip().strip("`").strip()
    if not value:
        return {}
    if value.startswith("```"):
        value = re.sub(r"^```[A-Za-z]*\s*", "", value)
        value = re.sub(r"\s*```$", "", value).strip()
        if not value:
            return {}
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        inner = _try_json(value) if value[0] == '"' else _try_literal(value)
        if isinstance(inner, str):
            return _coerce_args(inner, depth + 1)
        if isinstance(inner, dict):
            return inner
        return None
    if value[0] in "{[":
        parsed = _try_json(value)
        if parsed is None:
            parsed = _try_literal(value)
        return parsed if isinstance(parsed, dict) else None
    # JSON без внешних фигурных скобок: "date_from": "2026-11-01"
    for candidate in ("{" + value + "}", "{" + value.rstrip(",") + "}"):
        parsed = _try_json(candidate)
        if isinstance(parsed, dict):
            return parsed
    # Python kwargs: date_from="2026-11-01", direction="out"
    parsed = _try_literal("dict(" + value.rstrip(",") + ")")
    if isinstance(parsed, dict):
        return parsed
    # Последняя попытка: вытащить пары key=value / key: value.
    items: dict[str, Any] = {}
    for match in _KV_RE.finditer(value):
        token = match.group("val")
        token = token.replace("true", "True").replace("false", "False").replace("null", "None")
        parsed_value = _try_json(match.group("val"))
        if parsed_value is None:
            parsed_value = _try_literal(token)
        if parsed_value is not None:
            items[match.group("key")] = parsed_value
    return items or None


def _iter_json_objects(text: str) -> Iterable[tuple[dict, int, int]]:
    pos = 0
    while pos < len(text):
        idx = text.find("{", pos)
        if idx < 0:
            return
        try:
            obj, end = _JSON_DECODER.raw_decode(text, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            yield obj, idx, end
        pos = max(end, idx + 1)


def _from_mapping(obj: dict) -> tuple[str, Any] | None:
    """Достать (имя, аргументы) из OpenAI-подобного JSON."""
    function = obj.get("function")
    if isinstance(function, dict):
        name = function.get("name")
        if isinstance(name, str):
            args = function.get("arguments", function.get("args", function.get("parameters")))
            return name, args
    for key in ("name", "tool", "tool_name", "function_name"):
        name = obj.get(key)
        if isinstance(name, str):
            args = obj.get("arguments", obj.get("args", obj.get("parameters", obj.get("input"))))
            return name, args
    return None


def _make_call(raw_name: str, raw_args: Any, raw: str, start: int, end: int,
               allow_unknown: bool = False) -> PseudoCall | None:
    canonical = normalize_tool_name(raw_name)
    if canonical is None:
        if not allow_unknown:
            return None
        canonical = raw_name.strip()
    if raw_args is None and "arguments" not in raw and "args" not in raw:
        arguments: dict[str, Any] | None = {}
    else:
        arguments = _coerce_args(raw_args)
    return PseudoCall(canonical, arguments, raw, start, end, known=normalize_tool_name(raw_name) is not None)


def _extract_calls(text: str, allow_unknown: bool = False) -> list[PseudoCall]:
    calls: list[PseudoCall] = []

    # 1. Теги <tool_call>...</tool_call> — доверяем содержимому больше.
    for tag in _TAG_RE.finditer(text):
        content = tag.group(1).strip()
        before = len(calls)
        for obj, start, end in _iter_json_objects(content):
            pair = _from_mapping(obj)
            if pair:
                call = _make_call(pair[0], pair[1], text[tag.start():tag.end()],
                                  tag.start(), tag.end(), allow_unknown=True)
                if call:
                    calls.append(call)
        for match in _FUNC_RE.finditer(content):
            inner, close = _balanced(content, match.end() - 1)
            if inner is None:
                continue
            call = _make_call(match.group(1), inner, text[tag.start():tag.end()],
                              tag.start(), tag.end(), allow_unknown=True)
            if call:
                calls.append(call)
        if len(calls) == before:
            # Внутри тега может быть просто имя инструмента.
            call = _make_call(content, {}, text[tag.start():tag.end()],
                              tag.start(), tag.end(), allow_unknown=True)
            if call:
                calls.append(call)

    # 2. Обычный текст: имя(...) — только известные инструменты/алиасы.
    for match in _FUNC_RE.finditer(text):
        name = match.group(1)
        if normalize_tool_name(name) is None:
            continue
        inner, close = _balanced(text, match.end() - 1)
        if inner is None:
            continue
        call = _make_call(name, inner, text[match.start():close], match.start(), close)
        if call:
            calls.append(call)

    # 3. Имя: {...} / имя = {...}
    for match in _COLON_RE.finditer(text):
        name = match.group(1)
        if normalize_tool_name(name) is None:
            continue
        open_idx = text.find("{", match.end())
        if open_idx < 0:
            continue
        inner, close = _balanced(text, open_idx, "{", "}")
        if inner is None:
            continue
        call = _make_call(name, "{" + inner + "}", text[match.start():close], match.start(), close)
        if call:
            calls.append(call)

    # 4. JSON-объекты с name/tool/function. В обычном тексте — только известные.
    for obj, start, end in _iter_json_objects(text):
        pair = _from_mapping(obj)
        if not pair:
            continue
        call = _make_call(pair[0], pair[1], text[start:end], start, end)
        if call:
            calls.append(call)

    return calls


def extract_pseudo_calls(text: str) -> list[PseudoCall]:
    """Найти псевдо-вызовы в ответе модели. Неизвестные имена отбрасываются."""
    if not text:
        return []
    found = _extract_calls(text, allow_unknown=False)

    # Убираем дубли: JSON-объект может быть найден и целиком, и как вложенный.
    unique: list[PseudoCall] = []
    seen: set[tuple[str, str]] = set()
    for call in sorted(found, key=lambda item: (item.start, item.end)):
        try:
            args_key = json.dumps(call.arguments, ensure_ascii=False, sort_keys=True, default=str)
        except TypeError:
            args_key = repr(call.arguments)
        key = (call.name, args_key)
        if key in seen:
            continue
        # Более широкий вызов (тег/JSON) уже покрывает вложенный.
        if any(other.start <= call.start and call.end <= other.end for other in unique):
            continue
        seen.add(key)
        unique.append(call)
    return unique


def pseudo_call_marker(text: str) -> bool:
    """Похоже ли содержимое на псевдо-вызов, даже если имя неизвестно."""
    if not text:
        return False
    if _TAG_RE.search(text):
        return True
    if any(normalize_tool_name(match.group(1)) for match in _FUNC_RE.finditer(text)):
        return True
    for obj, _, _ in _iter_json_objects(text):
        if any(key in obj for key in ("name", "tool", "tool_name", "function", "function_name")):
            return True
    return False


def clean_pseudo_calls(text: str) -> str:
    """Убрать из текста псевдо-вызовы и служебные теги, оставив обычный ответ."""
    if not text:
        return ""
    spans: list[tuple[int, int]] = [(match.start(), match.end()) for match in _TAG_RE.finditer(text)]
    spans += [(call.start, call.end) for call in _extract_calls(text, allow_unknown=True)]
    # JSON с ключами name/tool/arguments, даже если имя неизвестно.
    for obj, start, end in _iter_json_objects(text):
        if any(key in obj for key in ("name", "tool", "tool_name", "function", "function_name")):
            spans.append((start, end))
    if not spans:
        return text.strip()
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    result = []
    cursor = 0
    for start, end in merged:
        result.append(text[cursor:start])
        cursor = max(cursor, end)
    result.append(text[cursor:])
    cleaned = "".join(result)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
