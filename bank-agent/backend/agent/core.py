"""Ядро агента: multi-step tool calling, human-in-the-loop, обработка ошибок, трассировка, объяснение."""
import json
from decimal import Decimal

from backend.agent.pending import PendingStore
from backend.agent.prompts import system_prompt
from backend.agent.tools import ToolContext, ToolRegistry, ToolResult
from backend.bank.models import BankError
from backend.bank.repository import BankRepository
from backend.config import Settings
from backend.llm.router import LLMUnavailableError, ModelRouter
from backend.logging_setup import log_event, session_ctx
from backend.schemas import (ChatRequest, ChatResponse, ConfirmResponse,
                             PendingAction, StepRecord)


def _short(d: dict, n: int = 300) -> str:
    s = json.dumps(d, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + "…"


def _assistant_dict(msg) -> dict:
    """Минимальный assistant-message для повторной отправки в API (без служебных полей SDK)."""
    d: dict = {"role": "assistant", "content": msg.content}
    if msg.tool_calls:
        d["tool_calls"] = [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                           for c in msg.tool_calls]
    return d


def _fmt(x: Decimal | float) -> str:
    return f"{Decimal(str(x)):,.2f}".replace(",", " ") + " ₽"


class BankAgent:
    def __init__(self, router: ModelRouter, repo: BankRepository, registry: ToolRegistry,
                 pending: PendingStore, settings: Settings):
        self.router, self.repo, self.registry, self.pending, self.s = router, repo, registry, pending, settings
        self.sessions: dict[str, list[dict]] = {}  # история без system-сообщения

    # ------------------------------------------------------------ chat
    def handle_chat(self, req: ChatRequest) -> ChatResponse:
        session_ctx.set(req.session_id)
        steps: list[StepRecord] = []

        def add(kind, title, ok=True, model=None, **detail) -> None:
            steps.append(StepRecord(index=len(steps) + 1, kind=kind, title=title, ok=ok, model=model, detail=detail))
            log_event("agent_step", kind=kind, title=title, ok=ok, model=model, **detail)

        log_event("chat_request", message=req.message)
        history = self.sessions.setdefault(req.session_id, [])
        mark = len(history)  # при сбое откатываем незавершённый ход, чтобы история осталась валидной
        try:
            # 1) быстрая классификация / защита (локальная модель)
            intent = self.router.classify(req.message)
            add("classify", f"Тип запроса: {intent.intent}", source=intent.source, safe=intent.safe)
            if not intent.safe or intent.intent in ("unsafe", "off_topic"):
                msg = ("Я помогаю только с банковскими задачами ИП: баланс, операции, платежи. "
                       "Этот запрос я выполнить не могу.")
                add("decision", "Запрос отклонён политикой безопасности", ok=False, intent=intent.intent)
                return self._resp(req, "refused", msg, steps)

            history.append({"role": "user", "content": req.message})
            ctx = ToolContext(self.repo, self.s, self.pending, req.session_id)

            # 2) цикл оркестрации
            for _ in range(self.s.agent_max_steps):
                messages = [{"role": "system", "content": system_prompt()}, *history[-self.s.history_max_messages:]]
                msg, model = self.router.orchestrate(messages, self.registry.schemas())
                add("model_call", "Модель выбрала действие" if msg.tool_calls else "Модель сформировала ответ",
                    model=model)
                if not msg.tool_calls:
                    text = msg.content or "Не удалось сформировать ответ."
                    history.append({"role": "assistant", "content": text})
                    add("decision", "Ответ сформирован")
                    return self._resp(req, "answer", text, steps)

                history.append(_assistant_dict(msg))
                terminal: ToolResult | None = None
                for tc in msg.tool_calls:  # ответить нужно на ВСЕ tool_calls
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    res = self.registry.execute(tc.function.name, args, ctx)
                    add("tool_call", f"{tc.function.name}", ok=res.ok, args=args, result=_short(res.data))
                    history.append({"role": "tool", "tool_call_id": tc.id,
                                    "content": json.dumps(res.data, ensure_ascii=False, default=str)})
                    if res.terminal and not terminal:
                        terminal = res
                if terminal:
                    return self._finish_terminal(req, terminal, history, steps, add)

            del history[mark:]
            add("error", "Превышен лимит шагов", ok=False)
            return self._resp(req, "error", "Не удалось завершить задачу за разумное число шагов. "
                              "Попробуйте уточнить запрос.", steps)

        except LLMUnavailableError:
            del history[mark:]
            add("error", "Обе модели недоступны", ok=False)
            return self._resp(req, "error", "Сервис ИИ временно недоступен. Данные не изменены. Повторите позже.", steps)
        except BankError as e:
            del history[mark:]
            add("error", f"Ошибка банка: {e.code}", ok=False)
            return self._resp(req, "error", e.message, steps)
        except Exception as e:  # последняя линия защиты: не падаем
            del history[mark:]
            log_event("unhandled_exception", level=40, error=repr(e))
            add("error", "Внутренняя ошибка", ok=False)
            return self._resp(req, "error", "Произошла внутренняя ошибка. Данные не изменены.", steps)

    def _finish_terminal(self, req, res: ToolResult, history, steps, add) -> ChatResponse:
        if res.terminal == "clarification":
            q, opts = res.data["question"], res.data.get("options") or []
            text = q + ("\n\nВарианты:\n" + "\n".join(f"• {o}" for o in opts) if opts else "")
            history.append({"role": "assistant", "content": text})
            add("decision", "Нужно уточнение — действие не выполнено", options=opts)
            return self._resp(req, "needs_clarification", text, steps)
        a = res.pending_action
        d = a.draft
        text = (f"Я подготовил платёж. **Он ещё не проведён** — подтвердите:\n\n"
                f"• Получатель: {d.counterparty.name} (ИНН {d.counterparty.inn})\n"
                f"• Сумма: {_fmt(d.amount)}\n• Назначение: {d.purpose}\n"
                f"• Баланс: {_fmt(d.balance_before)} → {_fmt(d.balance_after)}")
        history.append({"role": "assistant", "content": text})
        add("decision", "Платёж подготовлен, ожидается подтверждение пользователя", action_id=a.action_id)
        return self._resp(req, "needs_confirmation", text, steps, pending=a)

    def _resp(self, req: ChatRequest, status, message, steps, pending: PendingAction | None = None) -> ChatResponse:
        resp = ChatResponse(session_id=req.session_id, status=status, message=message, steps=steps,
                            explanation=self._explain(steps, status), pending_action=pending)
        log_event("chat_response", status=status, steps=len(steps))
        return resp

    @staticmethod
    def _explain(steps: list[StepRecord], status: str) -> str:
        """Детерминированное объяснение по трассе — не зависит от модели."""
        tools = [s for s in steps if s.kind == "tool_call"]
        lines = [f"**Шагов выполнено:** {len(steps)}."]
        if tools:
            lines.append("**Использованные данные:** " + ", ".join(
                f"`{s.title}`{'' if s.ok else ' (ошибка)'}" for s in tools) + ".")
        models = sorted({s.model for s in steps if s.model})
        if models:
            lines.append("**Модели:** " + ", ".join(models) + (" (был переключён фолбэк)" if "local" in models and
                         any(s.kind == "model_call" and s.model == "local" for s in steps) else "") + ".")
        lines.append({"answer": "**Итог:** ответ построен на данных банка из шагов выше.",
                      "needs_clarification": "**Итог:** данных недостаточно или запрос неоднозначен — действие не выполнено.",
                      "needs_confirmation": "**Итог:** платёж только подготовлен; деньги не списаны до вашего подтверждения.",
                      "refused": "**Итог:** запрос вне допустимой области, действий не выполнялось.",
                      "error": "**Итог:** произошла ошибка; средства не затронуты."}[status])
        return "\n\n".join(lines)

    # ------------------------------------------------------------ confirm
    def confirm(self, action_id: str, confirm: bool) -> ConfirmResponse | None:
        a = self.pending.get(action_id)
        if a is None:
            return None
        session_ctx.set(a.session_id)
        hist = self.sessions.setdefault(a.session_id, [])
        if a.status != "pending":
            return ConfirmResponse(action_id=action_id, status=a.status if a.status != "pending" else "failed",
                                   message=f"Действие уже в статусе «{a.status}».")
        if not confirm:
            a.status = "cancelled"
            msg = "Платёж отменён. Средства не списаны."
            log_event("payment_cancelled", action_id=action_id)
            hist.append({"role": "assistant", "content": msg})
            return ConfirmResponse(action_id=action_id, status="cancelled", message=msg)
        try:
            result = self.repo.execute_payment(a.draft)
        except BankError as e:
            a.status = "failed"
            log_event("payment_failed", level=40, action_id=action_id, code=e.code)
            msg = f"Платёж не проведён: {e.message}"
            hist.append({"role": "assistant", "content": msg})
            return ConfirmResponse(action_id=action_id, status="failed", message=msg)
        a.status = "confirmed"
        log_event("payment_executed", action_id=action_id, payment_id=result.payment_id,
                  amount=str(result.amount), counterparty=result.counterparty_name)
        msg = (f"Платёж {result.payment_id} проведён: {_fmt(result.amount)} → {result.counterparty_name}. "
               f"Остаток на счёте: {_fmt(result.balance_after)}.")
        hist.append({"role": "assistant", "content": msg})
        return ConfirmResponse(action_id=action_id, status="confirmed", message=msg, result=result)
