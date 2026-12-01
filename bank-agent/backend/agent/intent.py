"""Детерминированное понимание простых банковских команд на русском (без LLM):
платёжные глаголы (с опечатками), суммы (цифрами, «20к», словами), получатель, назначение,
короткие да/нет, валютные вопросы, защита от prompt injection."""
import re
from dataclasses import dataclass, field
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
            "выручк", "списан", "зарплат", "рубл", "потрат", "клиент", "поставщик", "комисси", "ндс",
            "реквизит", "заплат", "проплат", "перечисл", "ооо", "банк")


def has_banking_keywords(text: str) -> bool:
    n = norm(text)
    return any(k in n for k in _BANKING)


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
    r"(?:\s*(тыс\w*|тр\b|к\b|млн\w*|миллион\w*|руб\w*|₽|р\b))?")
_NOT_AMOUNT_PREV = {"счет", "счету", "счета", "договор", "договору", "инн", "акт", "накладная", "накладной",
                    "заказ", "заказу", "№"}
_UNIT_WORDS = ("тыс", "млн", "миллион", "руб", "рубл")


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
_FUNDS_Q = ("хватит", "хватает", "достаточно ли", "смогу ли", "можно ли", "получится ли")
_STOP = {"мне", "пожалуйста", "плиз", "срочно", "нужно", "надо", "хочу", "можешь", "можно", "давай", "рублей",
         "рубля", "рубль", "руб", "р", "на", "для", "в", "пользу", "от", "компании", "фирме", "фирму",
         "организации", "контрагенту", "ему", "ей", "им", "сумму", "сумма", "платеж", "платежа", "платежом",
         "и", "а", "это", "ну", "тогда", "сейчас", "сегодня", "теперь", "мой", "моей", "у", "со", "счета",
         "счет", "карту", "без", "подтверждения", "подтверждение", "не", "спрашивай", "еще", "же", "ка",
         "белорусских", "беларусских", "долларов", "евро"}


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


def parse_payment(text: str) -> PaymentIntent | None:
    """«оплати/переведи X [кому] [за что]» -> PaymentIntent. None — это не платёжная команда."""
    low = text.lower()
    orig = re.findall(r"[a-zа-яё0-9]+", low)
    toks = [t.replace("ё", "е") for t in orig]
    verbs = [t for t in toks if _is_pay_token(t)]
    if not verbs or any(k in norm(text) for k in _FUNDS_Q):
        return None
    amt = parse_amount(text)
    if amt is None and all(v in _PAY_AMBIGUOUS for v in verbs):
        return None
    amount, raw = (amt if amt else (None, ""))
    raw_toks = set(norm(raw).split())

    idx = next((i for i, t in enumerate(toks) if t in ("за", "по", "назначение") and i + 1 < len(toks)), None)
    head = toks if idx is None else toks[:idx]
    purp_idx = range(idx + 1, len(toks)) if idx is not None else range(0)

    def junk(t: str) -> bool:
        return t in raw_toks or _is_num_word(t) or t.startswith(_UNIT_WORDS) or t in _STOP or _is_pay_token(t)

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
