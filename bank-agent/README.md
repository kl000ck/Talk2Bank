# AI-агент для управления бизнес-банком ИП (прототип)

## Запуск
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # необязательно: EXTERNAL_API_KEY; локальная модель: ollama pull qwen2.5:7b-instruct
uvicorn backend.main:app --reload
pytest -q
```

На Windows проще дважды кликнуть `start.bat` в корне репозитория: он создаст
`.venv`, установит зависимости, подготовит `.env` и запустит сервер.

После запуска откройте `http://127.0.0.1:8000`. Frontend теперь встроен в FastAPI и
включает регистрацию, вход, светлую/тёмную тему, настройки, поиск операций и AI-чат.
Данные пользователей хранятся в `data/talk2bank.sqlite3`, пароли — только в виде
PBKDF2-хешей, авторизация — через HttpOnly-сессию.

## Структура
| Файл | Назначение |
|---|---|
| `frontend/` | Адаптивный dashboard: темы, auth, настройки, поиск операций, чат и подтверждение платежей |
| `app.py` | Старый Streamlit-интерфейс, оставлен для обратной совместимости |
| `backend/main.py` | FastAPI: auth, `/account`, `/transactions`, `/chat`, `/confirm-action`, `/confirm-action/resend`, `/auth/phone`, `/health`, `/logs` |
| `backend/auth.py` | Регистрация, вход, PBKDF2-пароли, телефон для SMS и HttpOnly-сессии в SQLite |
| `backend/phone.py` | Нормализация и маскирование телефонных номеров |
| `backend/sms.py` | SMS-провайдеры: mock для демо и webhook для реального шлюза |
| `backend/config.py` | Настройки обеих моделей, таймаутов, лимитов, логов (из `.env`) |
| `backend/logging_setup.py` | JSON-логи: stdout + `logs/agent.jsonl` + буфер для `/logs` |
| `backend/schemas.py` | API-схемы, трасса шагов, PendingAction |
| `backend/bank/repository.py` | Интерфейс `BankRepository` (слой абстракции) |
| `backend/bank/mock_repository.py` | Mock-банк ИП: счёт, контрагенты, операции, идемпотентные платежи, имитация сбоя |
| `backend/bank/models.py` | Доменные модели и `BankError` |
| `backend/llm/router.py` | `ModelRouter`: внешняя = оркестратор, локальная = классификатор + фолбэк |
| `backend/agent/tools.py` | Инструменты и их схемы; платёж проводить инструментом нельзя |
| `backend/agent/core.py` | Цикл агента, human-in-the-loop, ошибки, объяснение |
| `backend/agent/prompts.py` | Системный промпт |
| `backend/agent/pending.py` | Хранилище неподтверждённых платежей (TTL) |
| `tests/test_flow.py` | Тесты сценариев с поддельной LLM |
| `tests/test_auth.py` | Тесты регистрации, хеширования и сессий |
| `tests/test_sms.py` | Тесты SMS-кода: неверный код, лимит попыток, подтверждение из чата |

## Куда расширять
- Реальный банк: новый класс `BankRepository`, замена в `main.py`.
- Новый инструмент: схема + обработчик + `Tool(...)` в `build_registry()`.
- Хранилища сессий/pending — вынести в Redis/БД.
- Реальная SMS-доставка: `SMS_PROVIDER=webhook` и свой шлюз (см. ниже) или новый провайдер в `backend/sms.py`.

## SMS-подтверждение платежей

Каждый платёж проходит двухшаговое подтверждение:

1. Пользователь говорит «Оплати Ромашке 5000» — агент готовит черновик и
   отправляет на его номер SMS с 6-значным кодом.
2. Платёж проводится только после ввода этого кода в карточке подтверждения
   или сообщением в чат. Без кода, с неверным кодом или после истечения срока
   действия кода деньги не списываются.

Номер телефона указывается при регистрации и может быть изменён в настройках
(`POST /auth/phone`). Для существующих пользователей без телефона платёж
не готовится — интерфейс попросит добавить номер.

Параметры в `.env`:

```env
SMS_PROVIDER=mock          # mock | webhook
SMS_DEBUG=true             # показывать код в UI (только для mock-демо)
SMS_CODE_TTL_S=300         # срок жизни кода
SMS_MAX_ATTEMPTS=3         # попыток ввода
SMS_RESEND_COOLDOWN_S=60   # пауза между повторными SMS
SMS_MAX_RESENDS=5

# Для реальной отправки:
# SMS_PROVIDER=webhook
# SMS_DEBUG=false
SMS_WEBHOOK_URL=https://your-sms-gateway.example/send
SMS_WEBHOOK_TOKEN=change-me
SMS_SENDER=Talk2Bank
```

Webhook получает `POST` с JSON:

```json
{
  "phone": "+79001234567",
  "message": "Talk2Bank: код 123456 для подтверждения платежа 5 000,00 ₽ ...",
  "code": "123456",
  "sender": "Talk2Bank"
}
```

В `mock`-режиме SMS пишется в лог сервера, а при `SMS_DEBUG=true` код
дополнительно показывается в карточке платежа — это только для демонстрации.
Для production обязательно `SMS_PROVIDER=webhook` и `SMS_DEBUG=false`.

## Изолированный тестовый режим

Для ручной проверки платежных сценариев можно включить тестовые средства:

```env
TEST_MODE=true
# Необязательно, но рекомендуется при доступе не только с localhost:
TEST_MODE_TOP_UP_KEY=change-me
```

В интерфейсе появится отдельная функция «Пополнить тестовый баланс». Она вызывает
`POST /test-mode/top-up`, добавляет входящую операцию и доступна только при
`TEST_MODE=true` (и с ключом `X-Test-Mode-Key`, если он задан). Этот endpoint и
метод банка не входят в реестр инструментов AI-агента: агент не может пополнять
средства через чат, tool calling или обычную платёжную цепочку. В обычном режиме
функция выключена и endpoint возвращает 404.
