"""Нормализация и нечёткий поиск контрагентов: падежи («альфе»), опечатки, юр. формы (ООО/ИП)."""
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Sequence

LEGAL_FORMS = {"ооо", "ип", "ао", "пао", "зао", "оао", "нко"}


def norm(s: str) -> str:
    """нижний регистр, ё->е, всё кроме букв/цифр -> пробел."""
    return re.sub(r"[^a-zа-я0-9]+", " ", s.lower().replace("ё", "е")).strip()


def tokens(s: str) -> list[str]:
    return [t for t in norm(s).split() if t not in LEGAL_FORMS]


def stem(t: str) -> str:
    """Грубое отсечение падежного окончания: альфе/альфу/альфой -> альф."""
    if len(t) >= 7:
        return t[:-2]
    if len(t) >= 5:
        return t[:-1]
    return t


def tok_match(q: str, n: str) -> bool:
    if q == n:
        return True
    sq, sn = stem(q), stem(n)
    if len(sq) >= 3 and n.startswith(sq):
        return True
    if len(sn) >= 4 and q.startswith(sn):
        return True
    return min(len(q), len(n)) >= 5 and SequenceMatcher(None, q, n).ratio() >= 0.82


def rank(query: str, items: Sequence[Any]) -> list[tuple[int, Any]]:
    """Возвращает [(extras, item)] по возрастанию extras. extras = сколько «лишних» слов в названии
    (у «Альфа» 0, у «Альфа-Опт» 1) — точное совпадение побеждает частичное."""
    q = query.strip()
    if re.fullmatch(r"\d{9,12}", q):
        return [(0, i) for i in items if getattr(i, "inn", None) == q]
    qt = tokens(q)
    if not qt:
        return []
    out = []
    for it in items:
        nt = tokens(it.name)
        if nt and all(any(tok_match(a, b) for b in nt) for a in qt):
            out.append((max(0, len(nt) - len(qt)), it))
    out.sort(key=lambda x: x[0])
    return out


@dataclass
class Pick:
    best: Any | None          # однозначный победитель
    tied: list[Any]           # при неоднозначности — равноценные варианты
    alternatives: list[Any]   # менее точные совпадения (показываем пользователю)
    ambiguous: bool


def pick(ranked: list[tuple[int, Any]]) -> Pick:
    if not ranked:
        return Pick(None, [], [], False)
    top = ranked[0][0]
    leaders = [i for e, i in ranked if e == top]
    if len(leaders) == 1:
        return Pick(leaders[0], [], [i for e, i in ranked if e != top], False)
    return Pick(None, leaders, [], True)


def similar(query: str, items: Sequence[Any], limit: int = 3,
            threshold: float = 0.45) -> list[Any]:
    """Похожие названия для подсказки, когда точного совпадения нет."""
    q = norm(query)
    if not q:
        return []
    scored = []
    for item in items:
        name = norm(getattr(item, "name", ""))
        ratio = SequenceMatcher(None, q, name).ratio()
        if ratio >= threshold:
            scored.append((ratio, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:limit]]
