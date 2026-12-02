"""FastAPI: /chat, /confirm-action, /health, /logs.  Запуск: uvicorn backend.main:app --reload"""
from contextlib import asynccontextmanager
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles

from backend.agent.core import BankAgent
from backend.agent.pending import PendingStore
from backend.agent.tools import build_registry
from backend.auth import (AuthStore, DB_PATH, LoginRequest, RegisterRequest, SESSION_COOKIE,
                          UpdatePhoneRequest, require_user, set_session_cookie)
from backend.bank.user_repository import UserBankRepository
from backend.config import get_settings
from backend.llm.router import ModelRouter
from backend.logging_setup import get_logs, log_event, setup_logging
from backend.schemas import (ChatRequest, ChatResponse, ConfirmRequest, ConfirmResponse, DemoOutageRequest,
                             ResendSmsRequest, TestTopUpRequest)
from backend.sms import SmsService


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    setup_logging(s)
    app.state.auth = AuthStore()
    app.state.settings = s
    app.state.router = ModelRouter(s)
    app.state.sms = SmsService(s)
    app.state.agents = {}
    log_event("startup", external_model=s.external_model, local_model=s.local_model)
    yield


app = FastAPI(title="Bank AI Agent (prototype)", lifespan=lifespan)


def user_agent(user: dict) -> BankAgent:
    """Возвращает отдельный агентский контекст и банк для каждого пользователя."""
    user_id = int(user["id"])
    agent = app.state.agents.get(user_id)
    if agent is None:
        owner = user["username"]
        s = app.state.settings
        agent = BankAgent(
            app.state.router,
            UserBankRepository(user_id, owner, DB_PATH, outage=s.mock_bank_outage,
                               outage_operation=s.mock_bank_outage_operation),
            build_registry(),
            PendingStore(s.pending_ttl_s, s.sms_code_ttl_s, s.sms_max_attempts,
                         s.sms_resend_cooldown_s, s.sms_max_resends),
            s, app.state.sms, phone=user.get("phone", ""),
        )
        app.state.agents[user_id] = agent
    else:
        agent.phone = user.get("phone", "")  # номер мог измениться в настройках
    return agent


@app.post("/auth/register")
def register(req: RegisterRequest, response: Response) -> dict:
    user = app.state.auth.register(req)
    set_session_cookie(response, app.state.auth.create_session(user["id"]))
    return {"user": user}


@app.post("/auth/login")
def login(req: LoginRequest, response: Response) -> dict:
    user = app.state.auth.authenticate(req)
    set_session_cookie(response, app.state.auth.create_session(user["id"]))
    return {"user": user}


@app.post("/auth/logout")
def logout(request: Request, response: Response) -> dict:
    app.state.auth.delete_session(request.cookies.get(SESSION_COOKIE))
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True}


@app.get("/auth/me")
def me(request: Request) -> dict:
    return {"user": require_user(request)}


@app.post("/auth/phone")
def update_phone(req: UpdatePhoneRequest, request: Request) -> dict:
    """Сохраняет номер телефона для SMS-подтверждения платежей."""
    user = require_user(request)
    updated = app.state.auth.update_phone(int(user["id"]), req.phone)
    log_event("phone_updated", user_id=user["id"])
    return {"user": updated}


@app.get("/chat/history")
def chat_history(request: Request, session_id: str) -> dict:
    user = require_user(request)
    scoped_id = f"user:{user['id']}:{session_id}"
    return {"messages": app.state.auth.display_chat_history(user["id"], scoped_id)}


@app.get("/account")
def account(request: Request) -> dict:
    """Данные счёта для dashboard-фронтенда."""
    user = require_user(request)
    try:
        return user_agent(user).repo.get_account().model_dump(mode="json")
    except Exception as e:
        raise HTTPException(503, str(e)) from e


@app.get("/test-mode/status")
def test_mode_status(request: Request) -> dict:
    """Показывает UI, доступна ли отдельная функция тестового пополнения."""
    require_user(request)
    return {
        "enabled": app.state.settings.test_mode,
        "requires_key": bool(app.state.settings.test_mode_top_up_key),
        "max_payment_amount": str(app.state.settings.max_payment_amount),
    }


@app.get("/demo/outage")
def demo_outage_status(request: Request) -> dict:
    """Состояние точечной имитации ошибки банка для показа жюри."""
    user = require_user(request)
    settings = app.state.settings
    if not settings.demo_outage_control:
        raise HTTPException(404, "Демо-переключатель отключён")
    repo = user_agent(user).repo
    return {"enabled": bool(getattr(repo, "outage", False)),
            "operation": getattr(repo, "outage_operation", "all")}


@app.post("/demo/outage")
def set_demo_outage(req: DemoOutageRequest, request: Request) -> dict:
    """Включает ошибку только для выбранного банковского метода."""
    user = require_user(request)
    settings = app.state.settings
    if not settings.demo_outage_control:
        raise HTTPException(404, "Демо-переключатель отключён")
    repo = user_agent(user).repo
    repo.outage = req.enabled
    repo.outage_operation = req.operation
    log_event("demo_outage_changed", enabled=req.enabled, operation=req.operation)
    return {"enabled": req.enabled, "operation": req.operation}


@app.post("/test-mode/top-up")
def test_mode_top_up(req: TestTopUpRequest, request: Request,
                     x_test_mode_key: str | None = Header(default=None)) -> dict:
    """Зачислить mock-средства вручную. AI-агент этот endpoint не вызывает."""
    user = require_user(request)
    settings = app.state.settings
    if not settings.test_mode:
        raise HTTPException(404, "Тестовый режим выключен")
    if settings.test_mode_top_up_key and x_test_mode_key != settings.test_mode_top_up_key:
        raise HTTPException(403, "Неверный ключ тестового режима")
    if req.amount > Decimal(str(settings.test_mode_max_top_up_amount)):
        raise HTTPException(422, f"Максимальное тестовое пополнение: {settings.test_mode_max_top_up_amount:,.2f} BYN")
    try:
        transaction = user_agent(user).repo.top_up_for_test(req.amount, req.purpose)
        account_data = user_agent(user).repo.get_account()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc
    log_event("test_funds_added", user_id=user["id"], amount=str(req.amount), purpose=req.purpose)
    return {"account": account_data.model_dump(mode="json"), "transaction": transaction.model_dump(mode="json")}


@app.get("/transactions")
def transactions(request: Request, limit: int = 50, counterparty: str | None = None,
                 direction: str = "any", q: str | None = None,
                 ) -> dict:
    """Операции для списка и аналитики на dashboard-фронтенде."""
    agent = user_agent(require_user(request))
    try:
        rows = agent.repo.search_transactions(
            date_from=None, date_to=date.today(), counterparty_query=counterparty,
            direction=direction, text_query=q,
        )[:max(1, min(limit, 1000))]
        total_in = sum((row.amount for row in rows if row.amount > 0), 0)
        total_out = sum((row.amount for row in rows if row.amount < 0), 0)
        return {
            "count": len(rows),
            "total_in": str(total_in),
            "total_out": str(total_out),
            "transactions": [row.model_dump(mode="json") for row in rows],
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, str(e)) from e


@app.get("/analytics")
def analytics(request: Request, days: int = 30) -> dict:
    """Расчёты dashboard по операциям текущего пользователя."""
    agent = user_agent(require_user(request))
    try:
        days = max(7, min(days, 365))
        today = date.today()
        rows = agent.repo.search_transactions(date_from=today - timedelta(days=days - 1), date_to=today)
        by_day: dict[date, dict[str, Decimal]] = {
            today - timedelta(days=offset): {"income": Decimal("0"), "expense": Decimal("0")}
            for offset in range(days)
        }
        by_category: dict[str, Decimal] = {}
        for row in rows:
            bucket = by_day.setdefault(row.date, {"income": Decimal("0"), "expense": Decimal("0")})
            if row.amount > 0:
                bucket["income"] += row.amount
            else:
                bucket["expense"] += abs(row.amount)
                by_category[row.category] = by_category.get(row.category, Decimal("0")) + abs(row.amount)
        return {
            "days": days,
            "total_income": str(sum((item["income"] for item in by_day.values()), Decimal("0"))),
            "total_expense": str(sum((item["expense"] for item in by_day.values()), Decimal("0"))),
            "daily": [
                {"date": current.isoformat(), "income": str(by_day[current]["income"]),
                 "expense": str(by_day[current]["expense"])}
                for current in sorted(by_day)
            ],
            "categories": [{"category": category, "amount": str(amount)}
                           for category, amount in sorted(by_category.items(), key=lambda item: item[1], reverse=True)],
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, str(e)) from e


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request) -> ChatResponse:
    user = require_user(request)
    agent = user_agent(user)
    scoped = req.model_copy(update={"session_id": f"user:{user['id']}:{req.session_id}"})
    agent.sessions[scoped.session_id] = app.state.auth.load_chat_history(user["id"], scoped.session_id)
    result = agent.handle_chat(scoped)  # sync-def: FastAPI выполнит в threadpool
    app.state.auth.save_chat_history(user["id"], scoped.session_id, agent.sessions[scoped.session_id])
    result.session_id = req.session_id
    return result


@app.post("/confirm-action", response_model=ConfirmResponse)
def confirm_action(req: ConfirmRequest, request: Request) -> ConfirmResponse:
    user = require_user(request)
    agent = user_agent(user)
    res = agent.confirm(req.action_id, req.confirm, req.code)
    if res is not None:
        for session_id, history in agent.sessions.items():
            if session_id.startswith(f"user:{user['id']}:"):
                app.state.auth.save_chat_history(user["id"], session_id, history)
    if res is None:
        raise HTTPException(404, "Действие не найдено")
    return res


@app.post("/confirm-action/resend", response_model=ConfirmResponse)
def resend_sms(req: ResendSmsRequest, request: Request) -> ConfirmResponse:
    """Повторно отправляет SMS-код для неподтверждённого платежа."""
    user = require_user(request)
    agent = user_agent(user)
    res = agent.resend_code(req.action_id)
    if res is None:
        raise HTTPException(404, "Действие не найдено")
    return res


@app.get("/health")
def health(deep: bool = False) -> dict:
    settings = app.state.settings
    return {
        "status": "ok",
        "models": app.state.router.health(deep),
        "sms": {
            "provider": settings.sms_provider,
            "external_delivery": settings.sms_provider == "webhook",
            "configured": settings.sms_provider == "mock" or bool(settings.sms_webhook_url),
            "debug_code_enabled": settings.sms_debug,
        },
    }


@app.get("/logs")
def logs(request: Request, limit: int = 100, event: str | None = None, session_id: str | None = None) -> list[dict]:
    user = require_user(request)
    rows = get_logs(limit, event, session_id)
    prefix = f"user:{user['id']}:"
    return [row for row in rows if str(row.get("session_id", "")).startswith(prefix)]


# Новый фронтенд — статический, чтобы запускался одной командой вместе с API.
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
