"""Единая конфигурация приложения. Значения берутся из .env / переменных окружения."""
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Внешняя модель включается только отдельным флагом.
    enable_external_model: bool = False
    external_api_key: str = ""
    external_base_url: str | None = None
    external_model: str = "gpt-4o"
    external_timeout_s: float = 30.0
    external_max_retries: int = 1

    enable_local_fallback: bool = True
    local_base_url: str = "http://127.0.0.1:11434/v1"
    local_api_key: str = "ollama"
    local_model: str = "talk2bank-gemma"
    local_timeout_s: float = 180.0
    local_keep_alive: str = "30m"
    local_context: int = 3072
    local_max_tokens: int = 192
    local_final_max_tokens: int = 96
    local_tool_max_tokens: int = 96
    local_smalltalk_max_tokens: int = 48
    model_priority: Literal["external_first", "local_first"] = "local_first"

    agent_max_steps: int = 8
    query_rewrite: bool = True
    ai_understanding: bool = True
    tool_call_repair: bool = True
    tool_call_repair_max: int = 2
    history_max_messages: int = 30
    max_payment_amount: float = 1_000_000.0
    pending_ttl_s: int = 600

    sms_provider: Literal["mock", "webhook"] = "mock"
    sms_debug: bool = False
    sms_code_ttl_s: int = 300
    sms_max_attempts: int = 3
    sms_resend_cooldown_s: int = 60
    sms_max_resends: int = 5
    sms_webhook_url: str = ""
    sms_webhook_token: str = ""
    sms_sender: str = "Talk2Bank"
    sms_timeout_s: float = 10.0

    log_level: str = "INFO"
    log_file: str = "logs/agent.jsonl"
    log_buffer_size: int = 1000

    mock_bank_outage: bool = False
    mock_bank_outage_operation: str = "get_account"
    demo_outage_control: bool = True
    test_mode: bool = False
    test_mode_top_up_key: str = ""
    test_mode_max_top_up_amount: float = 10_000_000.0

@lru_cache
def get_settings() -> Settings:
    return Settings()
