"""Реальные данные хакатона VADAROD: клиенты, счета, контрагенты и платёжные документы.

JSON в ``data/hakaton_2026.json`` собран из предоставленных .docx:
- ``Клиенты список`` — 10 клиентов и их счета;
- ``Балансы счетов`` — остатки (сопоставлены с счетами клиентов);
- ``Контрагенты список`` — справочник (дубли CP-007/CP-010 объединены,
  отсутствующие CP-008/CP-011 восстановлены по реквизитам документов);
- ``Документы клиента *`` — 30 исполненных платёжных поручений PAYDOCBY.

Приложение использует статический снимок данных, потому что в архиве нет
рабочего base URL и JWT-токена банка. Слой ``BankRepository`` позволяет позже
заменить его на реальные вызовы API без изменения агента и UI.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from backend.bank.models import Counterparty, Transaction

DATA_PATH = Path(__file__).with_name("data") / "hakaton_2026.json"
CURRENCY = "BYN"

_CATEGORY_RULES = (
    ("rent", ("аренд",)),
    ("tax", ("налог", "ндс", "усн", "сбор", "пошлин")),
    ("logistics", ("доставк", "транспорт", "экспедир", "логистик", "перевозк")),
    ("services", ("услуг", "работ", "монтаж", "пусконалад", "сервис", "обслуж")),
)


def categorize(purpose: str) -> str:
    """Категория операции по назначению платежа; по умолчанию — поставщик."""
    text = (purpose or "").lower()
    for category, stems in _CATEGORY_RULES:
        if any(stem in text for stem in stems):
            return category
    return "supplier"


@dataclass(frozen=True)
class AccountSeed:
    number: str
    balance: Decimal


@dataclass(frozen=True)
class ClientProfile:
    client_id: int
    name: str
    unp: str
    client_type: str
    address: str
    chief_name: str
    chief_phone: str
    accounts: tuple[AccountSeed, ...]
    counterparty_ids: tuple[str, ...]
    transactions: tuple[Transaction, ...]

    @property
    def primary_account(self) -> AccountSeed:
        if not self.accounts:
            raise ValueError(f"У клиента {self.client_id} нет расчётных счетов")
        return self.accounts[0]


@dataclass(frozen=True)
class BankDataset:
    currency: str
    bank_name: str
    bic: str
    clients: dict[int, ClientProfile]
    counterparties: dict[str, Counterparty]
    demo_client_ids: tuple[int, ...]

    def profile(self, client_id: int) -> ClientProfile:
        try:
            return self.clients[client_id]
        except KeyError as exc:
            raise KeyError(f"Клиент {client_id} отсутствует в наборе данных") from exc

    def counterparties_for(self, profile: ClientProfile) -> list[Counterparty]:
        return [self.counterparties[cid] for cid in profile.counterparty_ids]

    def demo_profile_for_user(self, user_id: int) -> ClientProfile:
        """Стабильно закрепляет демо-клиента за пользователем по его id."""
        if not self.demo_client_ids:
            raise ValueError("В наборе данных не заданы demo_client_ids")
        index = (max(1, int(user_id)) - 1) % len(self.demo_client_ids)
        return self.profile(self.demo_client_ids[index])


@lru_cache(maxsize=1)
def get_dataset() -> BankDataset:
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    counterparties = {
        item["id"]: Counterparty(
            counterparty_id=item["id"],
            name=item["name"],
            inn=item["unp"],
            account_number=item["account"],
            bik=item["bic"],
            category="other",
        )
        for item in raw["counterparties"]
    }
    documents_by_client: dict[int, list[Transaction]] = {}
    for item in raw["documents"]:
        documents_by_client.setdefault(item["client_id"], []).append(
            Transaction(
                tx_id=item["tx_id"],
                date=date.fromisoformat(item["date"]),
                amount=Decimal(item["amount"]),
                counterparty_id=item["counterparty_id"],
                counterparty_name=item["counterparty_name"],
                purpose=item["purpose"],
                category=item["category"],
            )
        )
    clients = {}
    for item in raw["clients"]:
        profile = ClientProfile(
            client_id=item["id"],
            name=item["name"],
            unp=item["unp"],
            client_type=item["type"],
            address=item["address"],
            chief_name=item["chief_name"],
            chief_phone=item["chief_phone"],
            accounts=tuple(
                AccountSeed(number=account["number"], balance=Decimal(account["balance"]))
                for account in item["accounts"]
            ),
            counterparty_ids=tuple(item["counterparty_ids"]),
            transactions=tuple(documents_by_client.get(item["id"], [])),
        )
        clients[profile.client_id] = profile
    return BankDataset(
        currency=raw["currency"],
        bank_name=raw["bank"]["name"],
        bic=raw["bank"]["bic"],
        clients=clients,
        counterparties=counterparties,
        demo_client_ids=tuple(raw["demo_client_ids"]),
    )
