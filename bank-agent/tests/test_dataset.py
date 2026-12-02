"""Проверка целостности канонического синтетического набора VADAROD."""
from backend.bank.dataset import categorize, get_dataset
from backend.bank.matching import rank


def test_dataset_contains_all_source_records():
    dataset = get_dataset()

    assert dataset.currency == "BYN"
    assert dataset.bank_name == "ОАО 'СБЕР БАНК' Г.МИНСК"
    assert dataset.bic == "BPSBBY2X"
    assert len(dataset.clients) == 10
    assert len(dataset.counterparties) == 15
    assert {cp.counterparty_id for cp in dataset.counterparties.values()} == {
        f"CP-{number:03d}" for number in range(1, 16)
    }

    transactions = [tx for profile in dataset.clients.values() for tx in profile.transactions]
    assert len(transactions) == 30
    assert all(tx.amount < 0 for tx in transactions)  # в архиве только исходящие документы
    assert all(tx.counterparty_id in dataset.counterparties for tx in transactions)


def test_demo_profiles_have_accounts_balances_history_and_counterparties():
    dataset = get_dataset()

    assert [dataset.demo_profile_for_user(user_id).client_id for user_id in range(1, 8)] == [
        2000000020, 2000000021, 2000000030, 2000000031, 2000000032, 2000000022, 2000000020,
    ]
    for client_id in dataset.demo_client_ids:
        profile = dataset.profile(client_id)
        assert profile.primary_account.number.startswith("BY")
        assert profile.primary_account.balance >= 0
        assert profile.transactions
        assert profile.counterparty_ids
        assert all(cid in dataset.counterparties for cid in profile.counterparty_ids)


def test_category_inference_from_synthetic_purposes():
    assert categorize("Оплата по договору за товары") == "supplier"
    assert categorize("Оплата по счету за доставку") == "logistics"
    assert categorize("Оплата по акту за монтажные работы") == "services"
    assert categorize("Аренда офиса за месяц") == "rent"
    assert categorize("Налог на прибыль") == "tax"


def test_unp_lookup_uses_exact_match_for_nine_digit_identifiers():
    dataset = get_dataset()
    items = list(dataset.counterparties.values())

    assert [item.counterparty_id for _, item in rank("200000101", items)] == ["CP-001"]
    assert rank("2000000104", items) == []
