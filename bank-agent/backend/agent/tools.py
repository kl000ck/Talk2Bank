"""Инструменты агента: Pydantic-схемы аргументов + обработчики над BankRepository.
ВАЖНО: исполнения платежа среди инструментов НЕТ — модель может только подготовить черновик.
Проведение — только через /confirm-action после явного согласия пользователя."""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from backend.agent.pending import PendingStore
from backend.agent.tool_names import normalize_tool_args, normalize_tool_name
from backend.bank.models import BankError
from backend.bank.matching import pick, rank
from backend.bank.repository import BankRepository
from backend.config import Settings
from backend.logging_setup import log_event
from backend.phone import normalize_phone
from backend.schemas import PendingAction
from backend.sms import SmsSendError, SmsService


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


# ---------- обработчики ----------
def get_balance(_: NoArgs, c: ToolContext) -> ToolResult:
    acc = c.repo.get_account()
    return ToolResult(acc.model_dump(mode="json"))


def search_transactions(a: SearchTransactionsArgs, c: ToolContext) -> ToolResult:
    txs = c.repo.search_transactions(a.date_from, a.date_to, a.counterparty_query, a.direction,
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
    return ToolResult({"count": len(found), "ambiguous": p.ambiguous,
                       "best": dump(p.best) if p.best else None,
                       "tied": [dump(x) for x in p.tied], "matches": [dump(x) for x in found],
                       "hint": "ambiguous=true — вызови ask_clarification со списком tied." if p.ambiguous else ""})


def check_funds(a: CheckFundsArgs, c: ToolContext) -> ToolResult:
    bal, amt = c.repo.get_account().balance, _dec(a.amount)
    return ToolResult({"balance": str(bal), "amount": str(amt), "sufficient": bal >= amt,
                       "shortfall": str(max(amt - bal, Decimal(0)))})


def prepare_payment(a: PreparePaymentArgs, c: ToolContext) -> ToolResult:
    try:
        phone = normalize_phone(c.phone)
    except ValueError:
        return ToolResult({"error": "PHONE_REQUIRED",
                           "message": "Укажите номер телефона в настройках профиля — на него придёт SMS-код "
                                      "подтверждения. Без телефона платёж провести нельзя."}, ok=False)
    amount = _dec(a.amount)
    if amount > Decimal(str(c.settings.max_payment_amount)):
        return ToolResult({"error": "LIMIT_EXCEEDED",
                           "message": f"Сумма превышает лимит {c.settings.max_payment_amount:,.0f} BYN."}, ok=False)
    draft = c.repo.create_payment_draft(a.counterparty_id, amount, a.purpose)  # BankError ловится выше
    action = c.pending.create(c.session_id, draft)
    issued = c.pending.issue_sms_code(action.action_id, phone, debug=c.sms.expose_code)
    if issued is None:
        c.pending.cancel(action.action_id)
        return ToolResult({"error": "SMS_CODE_NOT_ISSUED",
                           "message": "Не удалось выдать SMS-код. Платёж не подготовлен."}, ok=False)
    code, _ = issued
    try:
        delivery = c.sms.send_payment_code(phone, code, amount, draft.counterparty.name)
    except SmsSendError as exc:
        c.pending.cancel(action.action_id)
        return ToolResult({"error": "SMS_SEND_FAILED",
                           "message": f"Не удалось отправить SMS с кодом: {exc}. Платёж не подготовлен."},
                          ok=False)
    log_event("sms_sent", action_id=action.action_id, phone=delivery.phone_masked,
              provider=delivery.provider)
    return ToolResult({"status": "awaiting_sms_confirmation", "action_id": action.action_id,
                       "phone_masked": delivery.phone_masked,
                       "note": "Платёж НЕ проведён. Нужен код из SMS."},
                      terminal="confirmation", pending_action=action)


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
        Tool("search_transactions", "Поиск операций по периоду, контрагенту, сумме, направлению; даёт итоги.",
             SearchTransactionsArgs, search_transactions),
        Tool("find_counterparty", "Найти контрагента по названию/УНП. Обязателен перед подготовкой платежа.",
             FindCounterpartyArgs, find_counterparty),
        Tool("check_funds", "Проверить, хватает ли средств на сумму.", CheckFundsArgs, check_funds),
        Tool("prepare_payment", "Подготовить черновик платежа и отправить SMS-код на номер пользователя (НЕ проводит его).",
             PreparePaymentArgs, prepare_payment),
        Tool("ask_clarification", "Задать пользователю уточняющий вопрос при нехватке данных или неоднозначности.",
             AskClarificationArgs, ask_clarification),
    ):
        r.register(t)
    return r
