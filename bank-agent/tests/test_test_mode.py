from backend.agent.tools import build_registry
from backend.config import Settings
from backend.sms import SmsService


def test_top_up_is_not_exposed_to_ai_agent():
    tool_names = {schema["function"]["name"] for schema in build_registry().schemas()}
    assert "top_up_for_test" not in tool_names


def test_test_mode_is_disabled_by_default():
    assert Settings(_env_file=None).test_mode is False


def test_test_mode_exposes_mock_sms_code_without_sms_debug():
    settings = Settings(_env_file=None, test_mode=True, sms_debug=False)
    service = SmsService(settings)

    delivery = service.send_payment_code("+375291234567", "123456", 5000, "ООО Альфа")

    assert service.expose_code is True
    assert delivery.debug_code == "123456"


def test_test_mode_does_not_expose_webhook_sms_code():
    settings = Settings(_env_file=None, test_mode=True, sms_provider="webhook")
    assert SmsService(settings).expose_code is False
