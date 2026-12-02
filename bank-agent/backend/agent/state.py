"""Состояние диалога: активная задача, последний вопрос агента, слоты платежа."""
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

@dataclass
class Option:
    name: str
    counterparty_id: str


@dataclass
class PaymentSlots:
    amount: Decimal | None = None
    recipient_query: str | None = None
    purpose: str | None = None
    purpose_words: list[str] = field(default_factory=list)
    cp_id: str | None = None
    cp_name: str | None = None
    alts: list[str] = field(default_factory=list)
    note: str = ""
    no_confirm_phrase: bool = False


Awaiting = Literal["recipient", "amount", "confirm", "llm_question"]


@dataclass
class SessionState:
    awaiting: Awaiting | None = None
    question: str = ""
    options: list[Option] = field(default_factory=list)
    slots: PaymentSlots = field(default_factory=PaymentSlots)
    action_id: str | None = None
    attempts: int = 0

    def reset(self) -> None:
        self.awaiting, self.question, self.options = None, "", []
        self.slots, self.action_id, self.attempts = PaymentSlots(), None, 0
