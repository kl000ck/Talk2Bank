"""Структурированные JSON-логи: stdout + файл (jsonl) + кольцевой буфер для эндпоинта /logs."""
import contextvars
import json
import logging
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import Settings

# session_id подмешивается во все события автоматически
session_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar("session_id", default=None)

_LOGGER = logging.getLogger("bank_agent")
_BUFFER: deque[dict[str, Any]] = deque(maxlen=1000)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(getattr(record, "payload", {"event": record.getMessage()}),
                          ensure_ascii=False, default=str)


class RingBufferHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        payload = getattr(record, "payload", None)
        if payload:
            _BUFFER.append(payload)


def setup_logging(s: Settings) -> None:
    global _BUFFER
    _BUFFER = deque(maxlen=s.log_buffer_size)
    _LOGGER.handlers.clear()
    _LOGGER.setLevel(s.log_level.upper())
    _LOGGER.propagate = False
    fmt = JsonFormatter()
    handlers: list[logging.Handler] = [logging.StreamHandler(), RingBufferHandler()]
    Path(s.log_file).parent.mkdir(parents=True, exist_ok=True)
    handlers.append(logging.FileHandler(s.log_file, encoding="utf-8"))
    for h in handlers:
        h.setFormatter(fmt)
        _LOGGER.addHandler(h)


def log_event(event: str, level: int = logging.INFO, **fields: Any) -> None:
    """Пишет одно структурированное событие. Примеры event: tool_call, model_switch, decision."""
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "level": logging.getLevelName(level),
        "event": event,
        "session_id": session_ctx.get(),
        **fields,
    }
    _LOGGER.log(level, event, extra={"payload": payload})


def get_logs(limit: int = 100, event: str | None = None, session_id: str | None = None) -> list[dict[str, Any]]:
    items = list(_BUFFER)
    if event:
        items = [i for i in items if i.get("event") == event]
    if session_id:
        items = [i for i in items if i.get("session_id") == session_id]
    return items[-limit:]
