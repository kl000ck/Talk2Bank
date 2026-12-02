"""Отправка SMS-кодов подтверждения платежей.

Провайдеры:
 - mock (по умолчанию) — сообщение не отправляется оператору, а код возвращается в API
  только при SMS_DEBUG=true или TEST_MODE=true, чтобы сценарий можно было проверить без шлюза;
- webhook — POST JSON на SMS_WEBHOOK_URL (можно подключить любой SMS-шлюз
  или собственный релей).

Для production задайте SMS_PROVIDER=webhook и SMS_DEBUG=false.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal

import httpx

from backend.config import Settings
from backend.phone import mask_phone

logger = logging.getLogger("bank_agent.sms")


class SmsSendError(Exception):
    """SMS-шлюз недоступен или отклонил отправку."""


@dataclass(frozen=True)
class SmsDelivery:
    provider: str
    phone_masked: str
    message_id: str | None = None
    debug_code: str | None = None


def _money(value: Decimal | str | float) -> str:
    return f"{Decimal(str(value)):,.2f}".replace(",", " ").replace(".", ",")


class SmsService:
    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def expose_code(self) -> bool:
        """Код доступен только локальному mock-SMS в явном тестовом режиме."""
        return (self.settings.sms_provider == "mock" and
                (self.settings.sms_debug or self.settings.test_mode))

    def send_payment_code(self, phone: str, code: str, amount: Decimal | str | float,
                          counterparty: str) -> SmsDelivery:
        minutes = max(1, self.settings.sms_code_ttl_s // 60)
        text = (f"Talk2Bank: код {code} для подтверждения платежа {_money(amount)} BYN "
                f"получателю {counterparty}. Никому не сообщайте. Действует {minutes} мин.")
        masked = mask_phone(phone)

        if self.settings.sms_provider == "mock":
            # Код не попадает в лог. В демо он возвращается только отдельным
            # полем API, а в production mock вообще должен быть выключен.
            logger.info("SMS (mock) имитирована для %s", masked)
            return SmsDelivery(
                provider="mock",
                phone_masked=masked,
                message_id=f"mock_{int(datetime.now(timezone.utc).timestamp() * 1000)}",
                debug_code=code if self.expose_code else None,
            )

        if self.settings.sms_provider == "webhook":
            return self._send_webhook(phone, masked, text, code)

        raise SmsSendError(f"Неизвестный SMS-провайдер: {self.settings.sms_provider}")

    def _send_webhook(self, phone: str, masked: str, text: str, code: str) -> SmsDelivery:
        url = self.settings.sms_webhook_url
        if not url:
            raise SmsSendError("SMS-шлюз не настроен: заполните SMS_WEBHOOK_URL.")
        headers = {"Content-Type": "application/json"}
        if self.settings.sms_webhook_token:
            headers["Authorization"] = f"Bearer {self.settings.sms_webhook_token}"
        payload = {
            "phone": phone,
            "message": text,
            "code": code,
            "sender": self.settings.sms_sender,
        }
        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=self.settings.sms_timeout_s)
            response.raise_for_status()
            data = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("SMS webhook error: %s", exc)
            raise SmsSendError("Не удалось отправить SMS. Попробуйте позже.") from exc
        return SmsDelivery(
            provider="webhook",
            phone_masked=masked,
            message_id=str(data.get("id") or data.get("message_id") or "") or None,
        )
