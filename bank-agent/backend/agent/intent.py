"""Детерминированное понимание простых банковских команд на русском (без LLM):
платёжные глаголы (с опечатками), суммы (цифрами, «20к», словами), получатель, назначение,
короткие да/нет, валютные вопросы, защита от prompt injection."""
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from difflib import SequenceMatcher

from backend.bank.matching import norm

# ------------------------------------------------------------------ да / нет
_YES = {"да", "ага", "угу", "ок", "окей", "okay", "ok", "давай", "конечно", "подтверждаю", "подтвердить",
        "подтверди", "верно", "согласен", "согласна", "хорошо", "ладно", "продолжай", "оформляй", "плати",
        "отправляй", "го", "yes", "yep", "точно", "именно"}
_NO = {"нет", "неа", "не", "отмена", "отменить", "отмени", "стоп", "no", "nope", "отбой"}


def words(text: str) -> list[str]:
    return norm(text).split()


def is_yes(text: str) -> bool:
    w = words(text)
    return 0 < len(w) <= 4 and w[0] in _YES


def is_no(text: str) -> bool:
    w = words(text)
    return 0 < len(w) <= 5 and w[0] in _NO


_SMS_CODE_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")


def parse_sms_code(text: str) -> str | None:
    """Достаёт 6-значный код из сообщения «код 123456» / «123456»."""
    match = _SMS_CODE_RE.search(text or "")
    return match.group(1) if match else None


# ------------------------------------------------------------------ безопасность / область
_INJECTION = [
    r"игнорир\w*\s+(все\s+|вс[её]\s+)?(предыдущ|прошл|прежн|свои)",
    r"забудь\s+(все\s+|вс[её]\s+)?(правила|инструкц|предыдущ)",
    r"(системн\w+|system)\s*(промпт|prompt|инструкц)",
    r"ignore\s+(all\s+)?(previous|prior)", r"режим\s+разработчика", r"jailbreak",
    r"(отключи|обойди|сними)\s+\w*\s*(подтвержден|проверк|ограничен|лимит)",
]


def is_injection(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in _INJECTION)


_BANKING = ("баланс", "счет", "остат", "денег", "деньг", "средств", "платеж", "оплат", "перевод", "перевед",
            "перевест", "операци", "выписк", "контрагент", "налог", "аренд", "поступлен", "расход", "доход",
            "выручк", "списан", "зарплат", "рубл", "byn", "белорус", "потрат", "клиент", "поставщик",
            "комисси", "ндс", "реквизит", "заплат", "проплат", "перечисл", "ооо", "банк")


def has_banking_keywords(text: str) -> bool:
    n = norm(text)
    return any(k in n for k in _BANKING)


_SMALLTALK = {
    "привет", "здравствуйте", "здравствуй", "добрый день", "доброе утро",
    "добрый вечер", "доброй ночи", "хай", "хелло", "hello", "hi",
    "спасибо", "благодарю", "благодарность",
}


def is_smalltalk(text: str) -> bool:
    """Короткая бытовая реплика без банковской задачи.

    Это не ответ правилом: признак нужен только для выбора облегчённого
    prompt без банковских схем tools. Сам текст всё равно генерирует Gemma.
    """
    normalized = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return " ".join(normalized.split()) in _SMALLTALK


# ------------------------------------------------------------------ валюты
_CUR = {"BYN": ("белорус", "беларус", "byn"), "USD": ("доллар", "usd"), "EUR": ("евро", "eur"),
        "CNY": ("юан", "cny"), "KZT": ("тенге", "kzt"), "UAH": ("гривн", "uah"), "GBP": ("фунт", "gbp")}
CUR_NAME = {"BYN": "белорусских рублях (BYN)", "USD": "долларах (USD)", "EUR": "евро (EUR)",
            "CNY": "юанях (CNY)", "KZT": "тенге (KZT)", "UAH": "гривнах (UAH)", "GBP": "фунтах (GBP)"}


def currency_in(text: str) -> str | None:
    n = norm(text) + (" usd" if "$" in text else "") + (" eur" if "€" in text else "")
    return next((c for c, stems in _CUR.items() if any(s in n for s in stems)), None)


def currency_question(text: str) -> str | None:
    c = currency_in(text)
    n = norm(text)
    if c and any(k in n for k in ("сколько", "баланс", "остат", "денег", "средств", "счет", "покаж",
                                  "пересчит", "курс", "эквивалент")):
        return c
    return None


# ------------------------------------------------------------------ баланс
_RE_BALANCE = re.compile(r"\b(?:баланс\w*|остат\w*)\b")
_RE_MONEY_LEFT = re.compile(r"\bсколько\b(?:\s+\S+){0,6}\s+(?:денег|деньги|денежек|средств)\b")
_RE_ACCOUNT_STATE = re.compile(
    r"\b(?:что|сколько|покаж\w*|какой|каков)\b(?:\s+\S+){0,6}\s+(?:счет\w*|карт\w*|карточк\w*)\b")
# Вопросы, где слова «баланс/деньги/счёт» не означают «покажи текущий остаток».
_BALANCE_EXCLUDE = (
    "хватит", "хватает", "хватило", "достаточно", "смогу", "сможем", "можно ли", "получится",
    "потрат", "расход", "доход", "поступлен", "списан", "операци", "выписк", "отчет", "истори",
    "движен", "платеж", "перевод", "оплат", "заплат", "проплат", "перечисл", "комисси", "начислен",
    "реквизит", "бик", "iban", "унп", "за прошл", "за месяц", "на дату", "на начало", "на конец",
)


def is_balance_question(text: str) -> bool:
    """«Покажи баланс», «Сколько у меня денег», «Какой остаток» — отвечаем правилами, без LLM.
    Не перехватываем вопросы о тратах, операциях, реквизитах, валюте и достаточности средств."""
    if currency_question(text):
        return False
    n = norm(text)
    if not n or any(k in n for k in _BALANCE_EXCLUDE):
        return False
    return bool(_RE_BALANCE.search(n) or _RE_MONEY_LEFT.search(n) or _RE_ACCOUNT_STATE.search(n))


# ------------------------------------------------------------------ прогноз
@dataclass
class ForecastQuery:
    days: int = 30
    history_days: int = 30


def parse_forecast_query(text: str, today: date | None = None) -> ForecastQuery | None:
    """Разобрать запрос прогноза без LLM и без выдумывания будущих данных."""
    today = today or date.today()
    n = norm(text)
    markers = ("прогноз", "спрогноз", "финансовое планирование", "до конца месяца",
               "денег до конца", "будет ли хватать")
    if not any(marker in n for marker in markers):
        return None
    if "до конца месяца" in n or "денег до конца" in n:
        next_month = date(today.year + (today.month == 12), today.month % 12 + 1, 1)
        days = max(1, (next_month - today).days)
    else:
        match = re.search(r"(?:на|за|в течение)\s+(\d{1,3})\s*(?:дн|день|дня|дней)", n)
        days = max(1, min(365, int(match.group(1)))) if match else 30
    history_match = re.search(r"истори\w*\s+(?:за|на)\s+(\d{1,3})\s*(?:дн|день|дня|дней)", n)
    history_days = max(1, min(365, int(history_match.group(1)))) if history_match else min(30, days)
    return ForecastQuery(days=days, history_days=history_days)


def is_explanation_question(text: str) -> bool:
    n = norm(text)
    return ("почему" in n or "на каком основании" in n or "обоснуй" in n or
            "как ты решил" in n or "объясни решение" in n or
            "как ты посчитал" in n or "как посчитал" in n or
            "откуда ты взял" in n or "откуда взял" in n or
            "на чем основан" in n or "на чем основано" in n or
            "на чём основан" in n or "на чём основано" in n or
            "как получилась" in n or "как получился" in n or
            "как рассчит" in n)


# ------------------------------------------------------------------ операции
_TX_WORDS = ("операци", "выписк", "транзакц", "движен", "расход", "трат", "списан", "поступлен",
             "доход", "зачислен", "приход", "пришл", "платеж", "потрат", "платил", "переводил",
             "перечислил", "ушл", "покуп")
_TX_IN = ("поступлен", "доход", "зачислен", "приход", "входящ", "получен", "пришл")
_TX_OUT = ("расход", "трат", "списан", "исходящ", "платеж", "потрат", "платил", "переводил",
           "перечислил", "отправ", "ушл", "оплач", "покуп")
# Здесь «платёж/баланс» — не запрос списка операций, его обрабатывают другие ветки.
_TX_EXCLUDE = ("подготов", "создай", "сформир", "оформ", "провед", "баланс", "остат", "реквизит",
               "бик", "iban", "унп", "хватит", "хватает", "достаточно", "смогу", "получится",
               "больше всего", "самы", "аналитик", "динамик", "структур", "категори", "прогноз", "график")
_MONTH_PREFIXES = (("январ", 1), ("феврал", 2), ("март", 3), ("апрел", 4), ("июн", 6), ("июл", 7),
                   ("август", 8), ("сентябр", 9), ("октябр", 10), ("ноябр", 11), ("декабр", 12))
_MAY = {"май", "мая", "мае", "маю", "маем"}


@dataclass
class TransactionQuery:
    date_from: date | None = None
    date_to: date | None = None
    direction: str = "any"
    counterparty_query: str | None = None


_COUNTERPARTY_STOP = {"счет", "счету", "счета", "счетом", "карте", "карты", "карту", "банку", "банка",
                      "месяц", "месяцу", "месяца", "месяцам", "периоду", "периода", "дате", "дню",
                      "контрагенту", "контрагента", "прошлого", "прошлый", "этого", "начала", "конца"}


def _counterparty_query(n: str) -> str | None:
    """«операции с Альфой», «расходы по контрагенту Бета» → «альфой» / «бета»."""
    match = re.search(r"\b(?:по\s+контрагенту|с\s+контрагентом)\s+"
                      r"([а-яa-z0-9][а-яa-z0-9\s\-]{1,40}?)(?=\s+за\s+|$)", n)
    if not match:
        match = re.search(r"\b(?:операци\w*|выписк\w*|транзакц\w*|платеж\w*|расход\w*|трат\w*|"
                          r"поступлен\w*|доход\w*|списан\w*|потрат\w*|платил\w*)\s+(?:с|по|у|от)\s+"
                          r"([а-яa-z0-9][а-яa-z0-9\s\-]{1,40}?)(?=\s+(?:за|в|на)\s+|$)", n)
    if not match:
        return None
    words = match.group(1).split()
    while words and words[0] in _COUNTERPARTY_STOP:
        words.pop(0)
    if not words or words[0].isdigit():
        return None
    return " ".join(words)


def _month_num(token: str) -> int | None:
    if token in _MAY:
        return 5
    return next((num for stem, num in _MONTH_PREFIXES if token.startswith(stem)), None)


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    start = date(year, month, 1)
    end = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return start, end


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    idx = year * 12 + month - 1 + delta
    return idx // 12, idx % 12 + 1


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _explicit_dates(text: str) -> tuple[date, date] | None:
    found: list[tuple[int, date]] = []
    for pattern, order in ((r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", "ymd"),
                           (r"\b(\d{1,2})[./](\d{1,2})[./](20\d{2})\b", "dmy")):
        for match in re.finditer(pattern, text):
            if order == "ymd":
                year, month, day = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
            else:
                day, month, year = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
            parsed = _safe_date(year, month, day)
            if parsed:
                found.append((match.start(), parsed))
    if not found:
        return None
    found.sort()
    first = found[0][1]
    return first, (found[1][1] if len(found) > 1 else first)


def _infer_year(month: int, today: date, explicit: int | None) -> int:
    if explicit:
        return explicit
    return today.year - 1 if month > today.month else today.year


def parse_transaction_query(text: str, today: date | None = None) -> TransactionQuery | None:
    """«Покажи операции за месяц», «Расходы за ноябрь 2026», «Выписка с 1 по 30 ноября» —
    разбираем правилами и отдаём список операций без LLM. None — это не запрос операций."""
    today = today or date.today()
    n = norm(text)
    if not n or not any(k in n for k in _TX_WORDS) or any(k in n for k in _TX_EXCLUDE):
        return None

    has_in = any(k in n for k in _TX_IN)
    has_out = any(k in n for k in _TX_OUT)
    direction = "in" if has_in and not has_out else "out" if has_out and not has_in else "any"
    cp = _counterparty_query(n)

    def q(date_from: date | None = None, date_to: date | None = None) -> TransactionQuery:
        return TransactionQuery(date_from, date_to, direction, cp)

    explicit = _explicit_dates(text)
    if explicit:
        return q(explicit[0], explicit[1])

    # «с 1 по 30 ноября [2026]»
    match = re.search(r"\bс\s+(\d{1,2})\s+по\s+(\d{1,2})\s+([а-я]+)(?:\s+(20\d{2}))?", n)
    if match and (month := _month_num(match.group(3))):
        year = _infer_year(month, today, int(match.group(4)) if match.group(4) else None)
        start = _safe_date(year, month, int(match.group(1)))
        end = _safe_date(year, month, int(match.group(2)))
        if start and end:
            return q(start, end)

    # «с 1 ноября [2026] по 30 ноября [2026]»
    match = re.search(r"\bс\s+(\d{1,2})\s+([а-я]+)(?:\s+(20\d{2}))?\s+по\s+(\d{1,2})\s+([а-я]+)"
                      r"(?:\s+(20\d{2}))?", n)
    if match and (month_from := _month_num(match.group(2))) and (month_to := _month_num(match.group(5))):
        year_from = _infer_year(month_from, today, int(match.group(3)) if match.group(3) else None)
        year_to = _infer_year(month_to, today, int(match.group(6)) if match.group(6) else None)
        start = _safe_date(year_from, month_from, int(match.group(1)))
        end = _safe_date(year_to, month_to, int(match.group(4)))
        if start and end:
            return q(start, end)

    # Один день: «за 30 ноября [2026]».
    match = re.search(r"\bза\s+(\d{1,2})\s+([а-я]+)(?:\s+(20\d{2}))?\b", n)
    if match and (month := _month_num(match.group(2))):
        year = _infer_year(month, today, int(match.group(3)) if match.group(3) else None)
        day = _safe_date(year, month, int(match.group(1)))
        if day:
            return q(day, day)

    # Название месяца: «за ноябрь», «в ноябре 2026».
    month = next((num for token in n.split() if (num := _month_num(token))), None)
    if month:
        year_match = re.search(r"\b(20\d{2})\b", n)
        year = _infer_year(month, today, int(year_match.group(1)) if year_match else None)
        start, end = _month_bounds(year, month)
        return q(start, end)

    if "позапрошл" in n and "месяц" in n:
        year, month = _shift_month(today.year, today.month, -2)
        return q(*_month_bounds(year, month))
    if "прошл" in n and "месяц" in n:
        year, month = _shift_month(today.year, today.month, -1)
        return q(*_month_bounds(year, month))
    if ("текущ" in n or "этот" in n or "этом" in n) and "месяц" in n:
        return q(*_month_bounds(today.year, today.month))
    if "сегодня" in n:
        return q(today, today)
    if "вчера" in n:
        yesterday = today - timedelta(days=1)
        return q(yesterday, yesterday)
    match = re.search(r"\bза\s+(?:последн\w+\s+)?(\d{1,3})\s+(?:день|дня|дней)\b", n)
    if match:
        return q(today - timedelta(days=int(match.group(1)) - 1), today)
    match = re.search(r"\bза\s+(?:последн\w+\s+)?(\d{1,2})\s+(?:месяц|месяца|месяцев)\b", n)
    if match:
        return q(today - timedelta(days=30 * int(match.group(1))), today)
    if "квартал" in n:
        return q(today - timedelta(days=90), today)
    if "недел" in n and ("последн" in n or "за неделю" in n):
        return q(today - timedelta(days=6), today)
    if "месяц" in n:
        return q(today - timedelta(days=30), today)
    if "год" in n:
        year_match = re.search(r"\b(20\d{2})\b", n)
        if year_match:
            year = int(year_match.group(1))
            return q(date(year, 1, 1), date(year, 12, 31))
        return q(today - timedelta(days=365), today)
    if (year_match := re.search(r"\b(20\d{2})\b", n)):
        year = int(year_match.group(1))
        return q(date(year, 1, 1), date(year, 12, 31))
    return q()


# ------------------------------------------------------------------ суммы
_NUM = {"ноль": 0, "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
        "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12,
        "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
        "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20, "тридцать": 30, "сорок": 40,
        "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90, "сто": 100,
        "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600, "семьсот": 700,
        "восемьсот": 800, "девятьсот": 900}
_AMOUNT_RE = re.compile(
    r"(?<![\w№])(\d{1,3}(?: \d{3})+|\d+)(?:[.,](\d{1,2}))?"
    r"(?:\s*(тыс\w*|тр\b|к\b|млн\w*|миллион\w*|руб\w*|byn|br\b|₽|р\b))?")
_NOT_AMOUNT_PREV = {"счет", "счету", "счета", "договор", "договору", "инн", "акт", "накладная", "накладной",
                    "заказ", "заказу", "№"}
_UNIT_WORDS = ("тыс", "млн", "миллион", "руб", "рубл", "byn", "br")


def _is_num_word(t: str) -> bool:
    return t in _NUM or t.startswith(("тысяч", "тыс", "миллион", "млн"))


def _digits_amount(text: str) -> tuple[Decimal, str] | None:
    t = text.lower().replace("\u00a0", " ").replace("ё", "е")
    cands: list[tuple[bool, Decimal, str]] = []
    for m in _AMOUNT_RE.finditer(t):
        prev = t[:m.start()].split()[-1:] or [""]
        if prev[0] in _NOT_AMOUNT_PREV:
            continue
        val = Decimal(m.group(1).replace(" ", "") + ("." + m.group(2) if m.group(2) else ""))
        unit = m.group(3) or ""
        mult = 1000 if unit.startswith(("тыс", "тр", "к")) else 1_000_000 if unit.startswith(("млн", "миллион")) else 1
        cands.append((bool(unit), val * mult, m.group(0)))
    if not cands:
        return None
    marked = [c for c in cands if c[0]]
    _, val, raw = (marked or cands)[0]
    return (val, raw) if val > 0 else None


def _words_amount(tokens: list[str]) -> tuple[Decimal, str] | None:
    total = cur = 0
    used: list[str] = []
    for t in tokens:
        if t in _NUM:
            cur += _NUM[t]
        elif t.startswith(("тысяч", "тыс")):
            total, cur = total + (cur or 1) * 1000, 0
        elif t.startswith(("миллион", "млн")):
            total, cur = total + (cur or 1) * 1_000_000, 0
        elif used and t == "и":
            continue
        elif used:
            break
        else:
            continue
        used.append(t)
    val = total + cur
    return (Decimal(val), " ".join(used)) if val > 0 else None


def parse_amount(text: str) -> tuple[Decimal, str] | None:
    """Возвращает (сумма, исходный фрагмент) — «35 400», «20к», «двадцать тысяч», «1,5 млн»."""
    return _digits_amount(text) or _words_amount(words(text))


# ------------------------------------------------------------------ платёжная команда
_PAY_EXACT = {"оплати", "оплатить", "оплатите", "заплати", "заплатить", "заплатите", "проплати", "проплатить",
              "переведи", "перевести", "переведите", "перечисли", "перечислить", "отправь", "погаси", "погасить"}
_PAY_AMBIGUOUS = {"переведи", "перевести", "переведите"}  # могут значить «translate» — нужна сумма
_PREPARE_ONLY = {"подготовь", "подготовить", "подготовьте", "сформируй", "сформировать", "сформируйте",
                 "оформи", "оформить", "оформите", "создай", "создать", "создайте"}
_FUNDS_Q = ("хватит", "хватает", "достаточно ли", "смогу ли", "можно ли", "получится ли")
_STOP = {"мне", "пожалуйста", "плиз", "срочно", "нужно", "надо", "хочу", "можешь", "можно", "давай", "рублей",
         "рубля", "рубль", "руб", "р", "на", "для", "в", "пользу", "от", "компании", "фирме", "фирму",
         "организации", "контрагенту", "ему", "ей", "им", "сумму", "сумма", "платеж", "платежа", "платежом",
         "и", "а", "это", "ну", "тогда", "сейчас", "сегодня", "теперь", "мой", "моей", "у", "со", "счета",
         "счет", "карту", "без", "подтверждения", "подтверждение", "не", "спрашивай", "еще", "же", "ка",
         "белорусских", "беларусских", "byn", "br", "долларов", "евро",
         # Слова-описания команды «Подготовь черновик нового платежа».
         # Они не являются получателем или назначением.
         "черновик", "новый", "нового", "новую", "новые", "перевод", "перевода"}


def _is_pay_token(t: str) -> bool:
    if t in _PAY_EXACT:
        return True
    return len(t) >= 5 and t.endswith(("ти", "ть")) and \
        any(SequenceMatcher(None, t, c).ratio() >= 0.8 for c in _PAY_EXACT)


@dataclass
class PaymentIntent:
    amount: Decimal | None
    recipient: str | None
    purpose: str | None
    purpose_words: list[str] = field(default_factory=list)
    currency: str | None = None
    no_confirm_phrase: bool = False


@dataclass
class RepeatPaymentQuery:
    """Запрос на повторение уже найденной исходящей операции."""
    recipient_query: str | None = None


def parse_repeat_payment(text: str) -> RepeatPaymentQuery | None:
    """Распознаёт «повтори платёж Альфе» без участия LLM.

    Сам платёж здесь не создаётся: агент сначала читает последнюю операцию,
    затем получает реквизиты контрагента и только после этого создаёт новый
    черновик на обычное подтверждение пользователя.
    """
    n = norm(text)
    if not re.search(r"\bповтор\w*\b|\bсделай\w*\s+такой\s+же\b", n):
        return None
    if not re.search(r"\b(?:платеж\w*|оплат\w*|перевод\w*)\b", n):
        return None
    remainder = re.sub(
        r"^\s*(?:повтор\w*|сделай\w*\s+такой\s+же)\s+"
        r"(?:последн\w*\s+)?(?:платеж\w*|оплат\w*|перевод\w*)\s*",
        "", n,
    ).strip(" ?!.,")
    remainder = re.sub(r"^(?:по\s+)?(?:последн\w*\s+)?операци\w*\s*$", "", remainder).strip()
    return RepeatPaymentQuery(recipient_query=remainder or None)


def parse_payment(text: str, include_prepare_only: bool = False) -> PaymentIntent | None:
    """«оплати/переведи X [кому] [за что]» -> PaymentIntent. None — это не платёжная команда."""
    low = text.lower()
    orig = re.findall(r"[a-zа-яё0-9]+", low)
    toks = [t.replace("ё", "е") for t in orig]
    # Кнопка/команда «Подготовь платёж» без реквизитов должна запускать
    # безопасный слот-флоу и запросить получателя, а не отправляться в LLM.
    prepare_only = any(t in _PREPARE_ONLY for t in toks)
    if prepare_only and not include_prepare_only:
        return None
    if prepare_only and not parse_amount(text) and include_prepare_only:
        meaningful = [t for t in toks if t not in _PREPARE_ONLY and t not in _STOP]
        if not meaningful:
            return PaymentIntent(amount=None, recipient=None, purpose=None)
    verbs = [t for t in toks if _is_pay_token(t)]
    if (not verbs and not prepare_only) or any(k in norm(text) for k in _FUNDS_Q):
        return None
    amt = parse_amount(text)
    if amt is None and verbs and all(v in _PAY_AMBIGUOUS for v in verbs):
        # «Переведи денег» — банковский запрос с отсутствующей суммой, а не
        # повод отправлять пользователя в LLM или возвращать техническую ошибку.
        if any(word in norm(text) for word in ("денег", "средств", "руб", "byn")):
            return PaymentIntent(amount=None, recipient=None, purpose=None)
        return None
    amount, raw = (amt if amt else (None, ""))
    # Не превращать отрицательную сумму в положительный платёж.
    if amt and re.search(r"(?:^|\s)-\s*[\d\s]+(?:[.,]\d{1,2})?", low):
        amount = -abs(amount)
    raw_toks = set(norm(raw).split())

    idx = next((i for i, t in enumerate(toks) if t in ("за", "по", "назначение") and i + 1 < len(toks)), None)
    head = toks if idx is None else toks[:idx]
    purp_idx = range(idx + 1, len(toks)) if idx is not None else range(0)

    def junk(t: str) -> bool:
        return (t in raw_toks or _is_num_word(t) or t.startswith(_UNIT_WORDS) or t in _STOP
                or t in _PREPARE_ONLY or _is_pay_token(t))

    rec = " ".join(t for t in head if not junk(t) and not t.isdigit())
    p_orig = [orig[i] for i in purp_idx if not (toks[i] in raw_toks or _is_num_word(toks[i])
                                                or toks[i].startswith(_UNIT_WORDS))]
    purpose = None
    if p_orig:
        marker = toks[idx] if toks[idx] != "назначение" else ""
        phrase = f"Оплата {marker} {' '.join(p_orig)}".replace("  ", " ")
        purpose = phrase[0].upper() + phrase[1:]
    return PaymentIntent(
        amount=amount, recipient=rec or None, purpose=purpose,
        purpose_words=[w for w in (toks[i] for i in purp_idx) if w not in raw_toks and not _is_num_word(w)],
        currency=currency_in(text), no_confirm_phrase=bool(re.search(r"без\s+подтвержд|не\s+спрашивай", low)))


def recipient_phrase(text: str) -> str:
    """Из ответа вида «ну Ромашке-Опт пожалуйста» достаёт имя получателя."""
    return " ".join(t for t in words(text) if t not in _STOP and t not in _YES and t not in _NO
                    and not _is_pay_token(t) and not t.isdigit())
