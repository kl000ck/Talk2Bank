"""Тесты SMS-подтверждения платежа на реальных данных VADAROD."""
import pytest

from backend.agent.core import BankAgent
from backend.agent.pending import PendingStore
from backend.agent.tools import build_registry
from backend.bank.mock_repository import MockBankRepository
from backend.config import Settings
from backend.llm.router import IntentResult
from backend.phone import mask_phone, normalize_phone
from backend.schemas import ChatRequest

PHONE = "+375291234567"
MASKED = "+37 ••• •••-45-67"


class FakeRouter:
    """Платёжные команды разбираются правилами, поэтому LLM не должна вызываться."""

    def classify(self, _):
        return IntentResult(intent="other_banking")

    def formalize(self, text):
        return text

    def orchestrate(self, *_):
        raise AssertionError("LLM не должна вызываться в платёжном сценарии")


def make_agent(phone: str = PHONE, max_attempts: int = 3,
               resend_cooldown_s: int = 60) -> BankAgent:
    settings = Settings(_env_file=None, log_file="logs/test.jsonl")
    return BankAgent(
        FakeRouter(), MockBankRepository(), build_registry(),
        PendingStore(60, sms_max_attempts=max_attempts, sms_resend_cooldown_s=resend_cooldown_s),
        settings, phone=phone,
    )


def say(agent: BankAgent, text: str):
    return agent.handle_chat(ChatRequest(session_id="sms-test", message=text))


def wrong_code(code: str) -> str:
    return "000000" if code != "000000" else "111111"


def test_phone_normalization_and_masking():
    assert normalize_phone("+375 (29) 123-45-67") == PHONE
    assert normalize_phone("+375 29 111-22-33") == "+375291112233"
    assert normalize_phone("8 (900) 123-45-67") == "+79001234567"
    assert mask_phone(PHONE) == MASKED
    with pytest.raises(ValueError):
        normalize_phone("не телефон")


def test_payment_requires_sms_code_then_executes():
    agent = make_agent()
    before = agent.repo.get_account().balance
    assert before == 24950

    response = say(agent, "Оплати альфе 5000")
    assert response.status == "needs_confirmation"
    action = response.pending_action
    assert action and action.sms_required and action.phone_masked == MASKED
    assert action.sms_debug_code
    assert agent.repo.get_account().balance == before

    invalid = agent.confirm(action.action_id, True, wrong_code(action.sms_debug_code))
    assert invalid.status == "invalid_code" and invalid.sms_attempts_left == 2
    assert agent.repo.get_account().balance == before

    confirmed = agent.confirm(action.action_id, True, action.sms_debug_code)
    assert confirmed.status == "confirmed"
    assert agent.repo.get_account().balance == before - 5000


def test_too_many_wrong_codes_cancel_payment():
    agent = make_agent(max_attempts=2)
    action = say(agent, "Оплати альфе 5000").pending_action
    bad = wrong_code(action.sms_debug_code)

    assert agent.confirm(action.action_id, True, bad).status == "invalid_code"
    assert agent.confirm(action.action_id, True, bad).status == "cancelled"
    # Даже правильный код уже не проведёт отменённый платёж.
    assert agent.confirm(action.action_id, True, action.sms_debug_code).status == "cancelled"


def test_sms_code_can_be_sent_as_chat_message():
    agent = make_agent()
    action = say(agent, "Оплати альфе 5000").pending_action

    response = say(agent, "Да")
    assert response.status == "needs_confirmation" and "код" in response.message.lower()

    response = say(agent, action.sms_debug_code)
    assert response.resolved_action.status == "confirmed"


def test_payment_without_phone_is_rejected():
    agent = make_agent(phone="")
    response = say(agent, "Оплати альфе 5000")
    assert response.status == "answer"
    assert "телефон" in response.message.lower()
    assert response.pending_action is None


def test_resend_invalidates_previous_code(monkeypatch):
    generated = iter([111111, 222222])
    monkeypatch.setattr("backend.agent.pending.secrets.randbelow", lambda _: next(generated))
    agent = make_agent(resend_cooldown_s=0)
    action = say(agent, "Оплати альфе 5000").pending_action
    assert action.sms_debug_code == "111111"

    resent = agent.resend_code(action.action_id)
    assert resent.status == "awaiting_sms"
    assert resent.sms_debug_code == "222222"

    rejected = agent.confirm(action.action_id, True, "111111")
    assert rejected.status == "invalid_code"
    confirmed = agent.confirm(action.action_id, True, "222222")
    assert confirmed.status == "confirmed"


def test_pending_action_does_not_expose_full_phone():
    action = say(make_agent(), "Оплати альфе 5000").pending_action
    payload = action.model_dump(mode="json")
    assert "phone" not in payload
    assert payload["phone_masked"] == MASKED
