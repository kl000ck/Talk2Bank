# AI-агент для управления бизнес-банком ИП (прототип)

## Запуск
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # впишите EXTERNAL_API_KEY; локальная модель: ollama pull qwen2.5:7b-instruct
uvicorn backend.main:app --reload          # терминал 1
streamlit run app.py                       # терминал 2
pytest -q                                  # тесты без реальных LLM
```

## Структура
| Файл | Назначение |
|---|---|
| `app.py` | Streamlit: чат, цепочка шагов, блок подтверждения платежа, объяснение, логи |
| `backend/main.py` | FastAPI: `/chat`, `/confirm-action`, `/health`, `/logs` |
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

## Куда расширять
- Реальный банк: новый класс `BankRepository`, замена в `main.py`.
- Новый инструмент: схема + обработчик + `Tool(...)` в `build_registry()`.
- Хранилища сессий/pending — вынести в Redis/БД.
