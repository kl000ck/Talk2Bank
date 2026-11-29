"""FastAPI: /chat, /confirm-action, /health, /logs.  Запуск: uvicorn backend.main:app --reload"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from backend.agent.core import BankAgent
from backend.agent.pending import PendingStore
from backend.agent.tools import build_registry
from backend.bank.mock_repository import MockBankRepository
from backend.config import get_settings
from backend.llm.router import ModelRouter
from backend.logging_setup import get_logs, log_event, setup_logging
from backend.schemas import ChatRequest, ChatResponse, ConfirmRequest, ConfirmResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    setup_logging(s)
    # Для реального банка замените MockBankRepository на свою реализацию BankRepository
    app.state.agent = BankAgent(ModelRouter(s), MockBankRepository(outage=s.mock_bank_outage),
                                build_registry(), PendingStore(s.pending_ttl_s), s)
    log_event("startup", external_model=s.external_model, local_model=s.local_model)
    yield


app = FastAPI(title="Bank AI Agent (prototype)", lifespan=lifespan)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    return app.state.agent.handle_chat(req)  # sync-def: FastAPI выполнит в threadpool


@app.post("/confirm-action", response_model=ConfirmResponse)
def confirm_action(req: ConfirmRequest) -> ConfirmResponse:
    res = app.state.agent.confirm(req.action_id, req.confirm)
    if res is None:
        raise HTTPException(404, "Действие не найдено")
    return res


@app.get("/health")
def health(deep: bool = False) -> dict:
    return {"status": "ok", "models": app.state.agent.router.health(deep)}


@app.get("/logs")
def logs(limit: int = 100, event: str | None = None, session_id: str | None = None) -> list[dict]:
    return get_logs(limit, event, session_id)
