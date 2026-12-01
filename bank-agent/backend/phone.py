"""Нормализация и маскирование телефонных номеров для SMS-подтверждения."""
from __future__ import annotations

import re

_PHONE_CHARS_RE = re.compile(r"^[+\d\s()\-]+$")


def normalize_phone(value: str) -> str:
    """Приводит номер к виду +<цифры страны и абонента>.

    Поддерживает российские форматы 8XXXXXXXXXX / +7XXXXXXXXXX и
    международные номера, записанные через +.
    """
    raw = (value or "").strip()
    if not raw:
        raise ValueError("Укажите номер телефона")
    if not _PHONE_CHARS_RE.fullmatch(raw):
        raise ValueError("Телефон может содержать только цифры, пробелы, +, скобки и дефисы")
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 10:  # 9001234567 -> +79001234567
        digits = "7" + digits
    elif len(digits) == 11 and digits[0] == "8":  # 89001234567 -> +79001234567
        digits = "7" + digits[1:]
    if not 10 <= len(digits) <= 15:
        raise ValueError("Введите корректный номер телефона")
    return "+" + digits


def mask_phone(value: str) -> str:
    """+79001234567 -> +79 ••• •••-45-67 (без раскрытия полного номера)."""
    digits = re.sub(r"\D", "", value or "")
    if len(digits) < 6:
        return ""
    return f"+{digits[:2]} ••• •••-{digits[-4:-2]}-{digits[-2:]}"
