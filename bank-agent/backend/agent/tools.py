"""Инструменты агента: Pydantic-схемы аргументов + обработчики над BankRepository.
ВАЖНО: исполнения платежа среди инструментов НЕТ — модель может только подготовить черновик.
Проведение — только через /confirm-action после явного согласия пользователя."""
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from backend.agent.pending import PendingStore
from backend.agent.tool_names import normalize_tool_args, normalize_tool_name
from backend.bank.models import BankError
from backend.bank.matching import pick, rank, similar
from backend.bank.repository import BankRepository
from backend.config import Settings
from backend.logging_setup import log_event
from backend.schemas import PendingAction
from backend.sms import SmsService


# ---------- схемы аргументов ----------
class NoArgs(BaseModel):
    pass


class SearchTransactionsArgs(BaseModel):
    date_from: date | None = Field(None, description="Начало периода, YYYY-MM-DD")
    date_to: date | None = Field(None, description="Конец периода, YYYY-MM-DD")
    counterparty_query: str | None = Field(None, description="Часть названия контрагента")
    direction: Literal["in", "out", "any"] = Field("any", description="in — поступления, out — списания")
    min_amount: float | None = None
    max_amount: float | None = None
    text_query: str | None = Field(None, description="Поиск по назначению платежа")


class FindCounterpartyArgs(BaseModel):
    query: str = Field(description="Название или УНП/ИНН контрагента в любой форме: «альфе», «ООО Альфа»")


class CheckFundsArgs(BaseModel):
    amount: float = Field(gt=0, description="Сумма в белорусских рублях (BYN)")


class PreparePaymentArgs(BaseModel):
    counterparty_id: str = Field(description="ID из find_counterparty")
    amount: float = Field(gt=0, description="Сумма в белорусских рублях (BYN)")
    purpose: str = Field(min_length=3, description="Назначение платежа")


class ForecastArgs(BaseModel):
    days: int = Field(default=30, ge=1, le=365, description="Горизонт прогноза в днях")
    history_days: int = Field(default=30, ge=1, le=365, description="Сколько последних дней истории использовать")


class AskClarificationArgs(BaseModel):
    question: str = Field(description="Уточняющий вопрос пользователю")
    options: list[str] = Field(default_factory=list, description="Варианты ответа, если есть")


# ---------- результат и контекст ----------
@dataclass
class ToolContext:
    repo: BankRepository
    settings: Settings
    pending: PendingStore
    session_id: str
    sms: SmsService
    phone: str = ""


@dataclass
class ToolResult:
    data: dict[str, Any]
    ok: bool = True
    terminal: Literal["clarification", "confirmation"] | None = None  # останавливает цикл агента
    pending_action: PendingAction | None = None


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any, ToolContext], ToolResult]

    def schema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": self.args_model.model_json_schema()}}


def _dec(x: float | None) -> Decimal | None:
    return None if x is None else Decimal(str(x))


SHORTFALL_OPTION_TEXTS = (
    "Уменьшить сумму",
    "Проверить ожидаемые поступления",
    "Показать последние расходы",
    "Подготовить платёж без исполнения",
)


# ---------- обработчики ----------
def get_balance(_: NoArgs, c: ToolContext) -> ToolResult:
    acc = c.repo.get_account()
    return ToolResult(acc.model_dump(mode="json"))


def search_transactions(a: SearchTransactionsArgs, c: ToolContext) -> ToolResult:
    counterparty_query = a.counterparty_query
    if counterparty_query:
        found = c.repo.find_counterparties(counterparty_query)
        picked = pick(rank(counterparty_query, found))
        if picked.ambiguous:
            return ToolResult({
                "count": 0, "total_in": "0", "total_out": "0", "transactions": [],
                "ambiguous": True, "query": counterparty_query,
                "tied": [x.model_dump(mode="json") for x in picked.tied],
                "hint": "Несколько контрагентов подходят одинаково. Задай ОДИН уточняющий "
                        "вопрос со списком tied и не показывай операции сразу по всем.",
            })
        if picked.best is None:
            similar_items = similar(counterparty_query, c.repo.list_counterparties())
            return ToolResult({
                "count": 0, "total_in": "0", "total_out": "0", "transactions": [],
                "not_found": True, "query": counterparty_query,
                "similar": [x.model_dump(mode="json") for x in similar_items],
                "hint": "Контрагент не найден. Предложи уточнить название или УНП, показать "
                        "похожие совпадения, найти по назначению платежа или посмотреть всех контрагентов.",
            })
        # Фильтруем ровно по выбранному контрагенту, а не по всем частичным совпадениям.
        counterparty_query = (counterparty_query if counterparty_query.strip().isdigit()
                              else picked.best.name)
    txs = c.repo.search_transactions(a.date_from, a.date_to, counterparty_query, a.direction,
                                     _dec(a.min_amount), _dec(a.max_amount), a.text_query)
    total_in = sum((t.amount for t in txs if t.amount > 0), Decimal(0))
    total_out = sum((t.amount for t in txs if t.amount < 0), Decimal(0))
    return ToolResult({"count": len(txs), "total_in": str(total_in), "total_out": str(total_out),
                       "transactions": [t.model_dump(mode="json") for t in txs[:50]]})


def find_counterparty(a: FindCounterpartyArgs, c: ToolContext) -> ToolResult:
    """best — однозначный победитель (точное название бьёт частичное: «Альфа» > «Альфа-Опт»);
    ambiguous=true — несколько равноценных, нужен ОДИН вопрос пользователю."""
    found = c.repo.find_counterparties(a.query)
    p = pick(rank(a.query, found))
    dump = lambda x: x.model_dump(mode="json")  # noqa: E731
    similar_items = similar(a.query, c.repo.list_counterparties()) if not found else []
    if p.ambiguous:
        hint = "ambiguous=true — вызови ask_clarification со списком tied."
    elif not found:
        hint = ("Контрагент не найден. Предложи уточнить название или УНП, показать похожие "
                "совпадения, найти по назначению платежа или посмотреть всех контрагентов.")
    else:
        hint = ""
    return ToolResult({"count": len(found), "ambiguous": p.ambiguous,
                       "best": dump(p.best) if p.best else None,
                       "tied": [dump(x) for x in p.tied], "matches": [dump(x) for x in found],
                       "similar": [dump(x) for x in similar_items], "not_found": not found,
                       "hint": hint})


def list_counterparties(_: NoArgs, c: ToolContext) -> ToolResult:
    items = c.repo.list_counterparties()
    return ToolResult({"count": len(items),
                       "counterparties": [x.model_dump(mode="json") for x in items[:100]]})


def check_funds(a: CheckFundsArgs, c: ToolContext) -> ToolResult:
    bal, amt = c.repo.get_account().balance, _dec(a.amount)
    sufficient = bal >= amt
    data = {"balance": str(bal), "amount": str(amt), "sufficient": sufficient,
            "shortfall": str(max(amt - bal, Decimal(0)))}
    if not sufficient:
        data["options"] = list(SHORTFALL_OPTION_TEXTS)
        data["hint"] = ("Средств не хватает. Предложи альтернативы: уменьшить сумму, проверить "
                        "ожидаемые поступления, показать последние расходы, подготовить платёж "
                        "без исполнения.")
    return ToolResult(data)


def prepare_payment(a: PreparePaymentArgs, c: ToolContext) -> ToolResult:
    amount = _dec(a.amount)
    if amount > Decimal(str(c.settings.max_payment_amount)):
        return ToolResult({"error": "LIMIT_EXCEEDED",
                           "message": f"Сумма превышает лимит {c.settings.max_payment_amount:,.0f} BYN."}, ok=False)
    balance = c.repo.get_account().balance
    if amount > balance:
        shortfall = amount - balance
        return ToolResult({
            "error": "INSUFFICIENT_FUNDS",
            "message": f"Недостаточно средств: не хватает {shortfall}, на счёте {balance}.",
            "balance": str(balance), "amount": str(amount), "shortfall": str(shortfall),
            "options": list(SHORTFALL_OPTION_TEXTS),
            "hint": "Платёж не подготовлен. Предложи альтернативы: уменьшить сумму, проверить "
                    "ожидаемые поступления, показать последние расходы, подготовить платёж без исполнения.",
        }, ok=False)
    draft = c.repo.create_payment_draft(a.counterparty_id, amount, a.purpose)  # BankError ловится выше
    action = c.pending.create(c.session_id, draft)
    # ВАЖНО: здесь только API подготовки черновика. Ни телефон, ни SMS, ни
    # платёжный endpoint до явного подтверждения пользователя не затрагиваются.
    return ToolResult({"status": "awaiting_user_confirmation", "action_id": action.action_id,
                       "draft": draft.model_dump(mode="json"),
                       "note": "Черновик подготовлен. Платёж НЕ отправлен и НЕ проведён."},
                       terminal="confirmation", pending_action=action)


def forecast_finances(a: ForecastArgs, c: ToolContext) -> ToolResult:
    """Строит прозрачный прогноз только по данным банковского репозитория.

    В синтетическом наборе нет отдельного API будущих списаний, поэтому это
    явно отражается в результате как пробел данных и допущение прогноза.
    """
    today = date.today()
    account = c.repo.get_account()
    start = today - timedelta(days=a.history_days - 1)
    transactions = c.repo.search_transactions(start, today, direction="any")
    # Если снимок данных старше текущей даты и окно оказалось пустым, не
    # выдаём ложное «нулевые расходы»: используем доступную историю целиком.
    fallback = False
    if not transactions:
        transactions = c.repo.search_transactions(direction="any")
        fallback = bool(transactions)

    expenses = [t for t in transactions if t.amount < 0]
    income = [t for t in transactions if t.amount > 0]
    total_expense = sum((abs(t.amount) for t in expenses), Decimal(0))
    total_income = sum((t.amount for t in income), Decimal(0))
    if transactions:
        first_date = min(t.date for t in transactions)
        last_date = max(t.date for t in transactions)
        observed_days = max(1, (last_date - first_date).days + 1)
    else:
        first_date = last_date = None
        observed_days = 0
    average_expense = (total_expense / observed_days) if observed_days else Decimal(0)
    projected_expense = (average_expense * a.days).quantize(Decimal("0.01"))
    projected_balance = (account.balance - projected_expense).quantize(Decimal("0.01"))
    money = lambda value: f"{value:,.2f}".replace(",", " ").replace(".", ",") + f" {account.currency}"
    return ToolResult({
        "horizon_days": a.days,
        "history_days_requested": a.history_days,
        "balance": str(account.balance),
        "balance_display": money(account.balance),
        "currency": account.currency,
        "transaction_count": len(transactions),
        "expense_count": len(expenses),
        "income_count": len(income),
        "total_expense": str(total_expense),
        "total_expense_display": money(total_expense),
        "total_income": str(total_income),
        "total_income_display": money(total_income),
        "observed_days": observed_days,
        "observed_from": first_date.isoformat() if first_date else None,
        "observed_to": last_date.isoformat() if last_date else None,
        "average_daily_expense": str(average_expense.quantize(Decimal("0.01"))),
        "projected_expense": str(projected_expense),
        "projected_expense_display": money(projected_expense),
        "projected_balance": str(projected_balance),
        "projected_balance_display": money(projected_balance),
        "sufficient": projected_balance >= 0,
        "fallback_to_available_history": fallback,
        "upcoming_debits_available": False,
        "assumptions": [
            "расходы в прогнозе повторяют средний дневной расход наблюдаемой истории",
            "будущие поступления и отдельный календарь предстоящих списаний не включены, так как их нет в mock API",
        ],
    })


def ask_clarification(a: AskClarificationArgs, _: ToolContext) -> ToolResult:
    return ToolResult({"question": a.question, "options": a.options}, terminal="clarification")


# ---------- реестр ----------
class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, t: Tool) -> None:
        self._tools[t.name] = t

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def names(self) -> set[str]:
        return set(self._tools)

    def resolve(self, name: str) -> str | None:
        """Каноническое имя по алиасу локальной модели (`getBalance` → `get_balance`)."""
        canonical = normalize_tool_name(name)
        return canonical if canonical in self._tools else None

    def execute(self, name: str, raw_args: dict, ctx: ToolContext) -> ToolResult:
        """Никогда не бросает исключений наружу: ошибки возвращаются модели как результат."""
        resolved = self.resolve(name)
        tool = self._tools.get(resolved or name)
        if tool is None:
            return ToolResult({"error": "UNKNOWN_TOOL", "message": f"Инструмента {name} нет."}, ok=False)
        try:
            args = normalize_tool_args(resolved or name, raw_args)
            return tool.handler(tool.args_model.model_validate(args), ctx)
        except BankError as e:
            return ToolResult({"error": e.code, "message": e.message}, ok=False)
        except ValueError as e:  # включая pydantic.ValidationError
            return ToolResult({"error": "INVALID_ARGUMENTS", "message": str(e)[:400]}, ok=False)
        except Exception as e:  # непредвиденный сбой инструмента не должен ломать историю диалога
            return ToolResult({"error": "TOOL_FAILURE", "message": f"{type(e).__name__}"}, ok=False)


def build_registry() -> ToolRegistry:
    r = ToolRegistry()
    for t in (
        Tool("get_balance", "Текущий баланс и реквизиты счёта клиента.", NoArgs, get_balance),
        Tool("search_transactions", "Поиск операций по периоду, контрагенту, сумме, направлению, назначению; даёт итоги.",
             SearchTransactionsArgs, search_transactions),
        Tool("find_counterparty", "Найти контрагента по названию/УНП. Обязателен перед подготовкой платежа. "
             "Если не найден — возвращает похожие совпадения и подсказки.",
             FindCounterpartyArgs, find_counterparty),
        Tool("list_counterparties", "Показать всех контрагентов клиента с УНП и реквизитами.",
             NoArgs, list_counterparties),
        Tool("check_funds", "Проверить, хватает ли средств на сумму. При нехватке возвращает shortfall и варианты действий.",
             CheckFundsArgs, check_funds),
        Tool("prepare_payment", "Сформировать черновик платежа без SMS и отправки; при нехватке средств возвращает варианты. "
             "Сначала показать черновик и получить явное подтверждение пользователя.",
             PreparePaymentArgs, prepare_payment),
        Tool("forecast_finances", "Рассчитать прогноз остатка по балансу и истории операций с указанием цифр и допущений.",
             ForecastArgs, forecast_finances),
        Tool("ask_clarification", "Задать пользователю уточняющий вопрос при нехватке данных или неоднозначности.",
             AskClarificationArgs, ask_clarification),
    ):
        r.register(t)
    return r
