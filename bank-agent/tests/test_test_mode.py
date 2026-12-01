from backend.agent.tools import build_registry
from backend.config import Settings


def test_top_up_is_not_exposed_to_ai_agent():
    tool_names = {schema["function"]["name"] for schema in build_registry().schemas()}
    assert "top_up_for_test" not in tool_names


def test_test_mode_is_disabled_by_default():
    assert Settings(_env_file=None).test_mode is False
