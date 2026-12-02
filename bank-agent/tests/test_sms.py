"""Тесты SMS-подтверждения платежа на синтетическом снимке VADAROD."""
import pytest

from backend.agent.core import BankAgent
from backend.agent.pending import PendingStore
from backend.agent.tools import build_registry
from backend.bank.mock_repository import MockBankRepository
from backend.config import Settings
from backend.llm.router import IntentResult
from backend.phone import mask_phone, normalize_phone
from backend.schemas import ChatRequest
from backend.sms import SmsService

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
    settings = Settings(_env_file=None, log_file="logs/test.jsonl", sms_debug=True)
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


def test_mock_sms_does_not_log_open_code(caplog):
    settings = Settings(_env_file=None, sms_debug=True)
    service = SmsService(settings)

    with caplog.at_level("INFO", logger="bank_agent.sms"):
        delivery = service.send_payment_code(PHONE, "123456", 5000, "ООО Альфа")

    assert delivery.debug_code == "123456"
    assert "123456" not in caplog.text
    assert "код" not in caplog.text.lower()


def test_sms_debug_is_disabled_by_default():
    assert Settings(_env_file=None).sms_debug is False


def test_payment_requires_sms_code_then_executes():
    agent = make_agent()
    before = agent.repo.get_account().balance
    assert before == 24950

    response = say(agent, "Оплати альфе 5000")
    assert response.status == "needs_confirmation"
    action = response.pending_action
    assert action and not action.sms_required and action.phone_masked is None
    assert action.sms_debug_code is None
    assert agent.repo.get_account().balance == before

    sms = agent.confirm(action.action_id, True)
    assert sms.status == "awaiting_sms" and sms.phone_masked == MASKED
    code = sms.sms_debug_code
    invalid = agent.confirm(action.action_id, True, wrong_code(code))
    assert invalid.status == "invalid_code" and invalid.sms_attempts_left == 2
    assert agent.repo.get_account().balance == before

    confirmed = agent.confirm(action.action_id, True, code)
    assert confirmed.status == "confirmed"
    assert agent.repo.get_account().balance == before - 5000


def test_too_many_wrong_codes_cancel_payment():
    agent = make_agent(max_attempts=2)
    action = say(agent, "Оплати альфе 5000").pending_action
    sms = agent.confirm(action.action_id, True)
    bad = wrong_code(sms.sms_debug_code)

    assert agent.confirm(action.action_id, True, bad).status == "invalid_code"
    assert agent.confirm(action.action_id, True, bad).status == "cancelled"
    # Даже правильный код уже не проведёт отменённый платёж.
    assert agent.confirm(action.action_id, True, sms.sms_debug_code).status == "cancelled"


def test_sms_code_can_be_sent_as_chat_message():
    agent = make_agent()
    action = say(agent, "Оплати альфе 5000").pending_action

    response = say(agent, "Да")
    assert response.status == "needs_confirmation" and "код" in response.message.lower()

    response = say(agent, response.pending_action.sms_debug_code)
    assert response.resolved_action.status == "confirmed"


def test_payment_without_phone_is_rejected():
    agent = make_agent(phone="")
    response = say(agent, "Оплати альфе 5000")
    assert response.status == "needs_confirmation"
    assert response.pending_action is not None
    confirmation = agent.confirm(response.pending_action.action_id, True)
    assert confirmation.status == "awaiting_confirmation"
    assert "телефон" in confirmation.message.lower()


def test_resend_invalidates_previous_code(monkeypatch):
    generated = iter([111111, 222222])
    monkeypatch.setattr("backend.agent.pending.secrets.randbelow", lambda _: next(generated))
    agent = make_agent(resend_cooldown_s=0)
    action = say(agent, "Оплати альфе 5000").pending_action
    started = agent.confirm(action.action_id, True)
    action = agent.pending.get(action.action_id)
    assert started.sms_debug_code == "111111"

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
    # До явного «да» номер и SMS-челлендж не создаются.
    assert payload["phone_masked"] is None
    started = make_agent()
    pending = say(started, "Оплати альфе 5000").pending_action
    sms = started.confirm(pending.action_id, True)
    assert sms.phone_masked == MASKED
