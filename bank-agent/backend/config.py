"""Единая конфигурация приложения. Значения берутся из .env / переменных окружения."""
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Внешняя модель ----------------------------------------------------
    # Даже случайно оставленный ключ не должен включать передачу банковской
    # истории наружу. Подключение разрешается только явным флагом.
    enable_external_model: bool = False
    external_api_key: str = ""
    external_base_url: str | None = None
    external_model: str = "gpt-4o"
    external_timeout_s: float = 30.0
    external_max_retries: int = 1

    # --- Локальный AI-провайдер (OpenAI-совместимый endpoint) ---
    enable_local_fallback: bool = True
    local_base_url: str = "http://127.0.0.1:11434/v1"
    local_api_key: str = "ollama"
    # Локальный профиль создан из orieg/gemma3-tools:12b-ft с коротким
    # контекстом и ответом для работы на CPU. Базовая нейросеть та же Gemma.
    local_model: str = "talk2bank-gemma"
    local_timeout_s: float = 180.0
    # Не выгружать 7+ GB Gemma между соседними сообщениями.
    local_keep_alive: str = "30m"
    # 3072 достаточно для компактных direct-AI промптов и tool-схем.
    local_context: int = 3072
    # Ограничиваем длину ответа: банковские ответы короткие, а генерация
    # длинного текста на локальной 12B-модели заметно замедляет интерфейс.
    local_max_tokens: int = 192
    # После tool call модель получает уже готовые факты; для финальной
    # формулировки обычно достаточно 128 токенов.
    local_final_max_tokens: int = 96
    local_tool_max_tokens: int = 96
    local_smalltalk_max_tokens: int = 48
    # external_first — сначала внешняя, local_first — сразу локальная.
    # Пока внешний ключ пуст, используется только локальная модель.
    model_priority: Literal["external_first", "local_first"] = "local_first"

    # --- Агент / политики ---
    agent_max_steps: int = 8
    # Нулевой запрос: переформулировать запрос в формальный банковский язык
    # перед LLM-анализом.
    query_rewrite: bool = True
    # Оставлено для совместимости со старой трассировкой понимания. В новом
    # режиме direct-orchestrator отдельный вызов понимания не выполняется:
    # Gemma сразу ведёт диалог и выбирает банковские инструменты.
    ai_understanding: bool = True
    # Восстанавливать псевдо-вызовы локальной модели (getBalance(), JSON и т.п.).
    tool_call_repair: bool = True
    tool_call_repair_max: int = 2
    history_max_messages: int = 30
    max_payment_amount: float = 1_000_000.0
    pending_ttl_s: int = 600

    # --- SMS-подтверждение платежей ---
    # mock — код не пишется в лог; при явном SMS_DEBUG или TEST_MODE возвращается в UI демо.
    # webhook — отправка POST-запросом на SMS_WEBHOOK_URL.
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

    # --- Логирование ---
    log_level: str = "INFO"
    log_file: str = "logs/agent.jsonl"
    log_buffer_size: int = 1000

    # --- Mock-банк ---
    mock_bank_outage: bool = False
    # Для демо можно отказать только одной операции, а не «уронить» весь банк.
    mock_bank_outage_operation: str = "get_account"
    demo_outage_control: bool = True
    # --- Изолированный тестовый режим ---
    # По умолчанию выключен: пополнение не должно существовать в обычной среде.
    test_mode: bool = False
    test_mode_top_up_key: str = ""
    test_mode_max_top_up_amount: float = 10_000_000.0

@lru_cache
def get_settings() -> Settings:
    return Settings()
