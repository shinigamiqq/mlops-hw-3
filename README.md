# NimbusDesk Support Agent — ДЗ 3

Реализация задания из [ASSIGNMENT.md](ASSIGNMENT.md): FastAPI SSE-агент, PostgreSQL как источник истины, Qdrant для RAG и семантической памяти, отдельный HTTP-сервис предметной области и Jaeger для трассировки.

## Быстрый запуск (Windows PowerShell)

Требуются Docker Desktop с Compose v2 и доступ к API DeepSeek. Из каталога проекта:

```powershell
Copy-Item .env.example .env
notepad .env
```

В `.env` задай `DEEPSEEK_API_KEY` локально (ключ можно получить в кабинете DeepSeek API). Модель по умолчанию — `deepseek-flash`, endpoint — `https://api.deepseek.com` (модель можно переопределить через `DEEPSEEK_MODEL`); пакет `openai` используется только как клиент совместимого API. Не добавляй `.env` в репозиторий и не отправляй ключ в чат.

Если `.env` уже был создан для OpenAI, замени `OPENAI_API_KEY` на `DEEPSEEK_API_KEY` и удали старые `OPENAI_*` настройки. После изменения пересоздай контейнер приложения командой `docker compose up -d --build --force-recreate app`.

```powershell
docker compose up -d --build
docker compose ps
docker compose exec app python tools/validate_data.py
docker compose exec app python scripts/seed.py
docker compose exec app python scripts/index_knowledge.py
docker compose exec app python scripts/rebuild_memory_index.py
docker compose exec app python scripts/check_rag.py
docker compose exec app python -m pytest -q tests
```

Или `make up`, затем `make index` и `make test` (если GNU Make установлен). Первый запуск загружает зависимости и embedding-модель, поэтому может занять несколько минут.

Адреса:

- Agent API / Swagger: http://localhost:8000/docs
- Nimbus domain API: http://localhost:8001/docs
- Jaeger UI: http://localhost:16686
- Qdrant: http://localhost:6333/dashboard

`GET /health` отдельно показывает PostgreSQL, Qdrant, Nimbus API и наличие ключа LLM. Значение `llm: configured` означает, что ключ задан; оно не является платным тестовым запросом к провайдеру.

## Пользователи тестового стенда

Токены по умолчанию в `.env.example`: `dev-alice-token`, `dev-anton-token`, `dev-olga-token`, `dev-boris-token`. Для локальной проверки это тестовые значения; замени их перед любым общим размещением. Запросы передают токен как `Authorization: Bearer ...`.

Пример PowerShell (UTF-8 без BOM):

```powershell
$body = @{ session_id = 'demo-1'; message = 'Какие правила действуют для загрузки файлов?' } | ConvertTo-Json -Compress
[IO.File]::WriteAllText("$PWD\chat_request.json", $body, [Text.UTF8Encoding]::new($false))
curl.exe -N -X POST http://localhost:8000/chat `
  -H 'Authorization: Bearer dev-alice-token' `
  -H 'Content-Type: application/json' `
  --data-binary '@chat_request.json'
```

SSE-события: `start`, `status`, `token`, `done`, `error`. Только событие `token` содержит текст ответа; служебные события не учитываются как TTFT.

## Поток создания обращения

1. Пользователь просит подготовить обращение. Агент вызывает `prepare_ticket_proposal`; создаётся только черновик без тикета. Ответ содержит `proposal_id` и `revision`.
2. Клиент получает список предложений: `GET /tickets/proposals?session_id=...`.
3. После просмотра пользователь отдельно подтверждает конкретную ревизию: `POST /tickets/proposals/{proposal_id}/confirm` с `revision`.
4. Клиент отдельно создаёт тикет: `POST /tickets/proposals/{proposal_id}/create` с той же `revision`. Сервер генерирует стабильный ключ из владельца и `proposal_id`, а доменный API хранит `IdempotencyRecord`. Повтор возвращает тот же `ticket_id`.
5. Редактирование через `PUT /tickets/proposals/{proposal_id}` пересчитывает revision и снимает подтверждение.

Свободное сообщение «да» не является API-подтверждением. Черновик, подтверждение и создание — три отдельных шага.

## Долговременная память

- `POST /memories`: сохранить `{memory_key, value}`.
- `GET /memories`: список активных фактов текущего пользователя.
- `PUT /memories/{memory_key}`: обновить факт (версия увеличивается).
- `DELETE /memories/{memory_key}`: soft-delete и увеличение версии.

В обычном чате эти операции доступны и через инструменты `save_memory`, `update_memory` и `delete_memory`, но вызываются только по явной просьбе пользователя. PostgreSQL — источник истины. Qdrant содержит только семантический индекс. Каждый найденный вектор повторно проверяется по `user_id`, `memory_id`, `version` и `deleted` в PostgreSQL. При отставании или недоступности Qdrant удалённая/старая память не возвращается. Восстановление индекса: `docker compose exec app python scripts/rebuild_memory_index.py`.

## Baseline / candidate

`configs/baseline.yaml` и `configs/candidate.yaml` версионируют настройки. Candidate меняет только `rag.top_k` с 5 на 8; остальные параметры сохранены. Чтобы переключить версию:

```powershell
# В .env выставить AGENT_CONFIG=baseline или AGENT_CONFIG=candidate
# затем пересоздать только приложение, не удаляя volumes:
docker compose up -d --build --force-recreate app
Invoke-RestMethod http://localhost:8000/health
```

Версия в health должна быть `baseline-1.0` или `candidate-2.0`. После каждого переключения запускай отдельную оценку. Возврат на baseline выполняется тем же способом, с `AGENT_CONFIG=baseline`; PostgreSQL и Qdrant volumes сохраняются.

```powershell
docker compose exec app python scripts/evaluate.py --config baseline --split eval --runs 2
docker compose exec app python scripts/evaluate.py --config candidate --split eval --runs 2
```

Оценка требует реального настроенного ключа в работающем приложении. Скрипт сохраняет отдельные попытки, ответы, источники, trace events и автоматические проверки известных фактов/инструментов. Свободно сформулированные `expected_effects` и `forbidden_effects` оставлены для ручной проверки и не выдаются за автоматически проверенные. Операция `restart_application` в eval runner не перезапускает Docker; она явно помечается, а долговременность проверяется новым session_id. Сценарии `data/cases_custom.jsonl` добавляют 12 независимых проверок; см. категории и expected effects в JSONL.

## Нагрузочный тест

После выбора конфигурации и настройки модели:

```powershell
docker compose exec app python scripts/load_test.py --config baseline --concurrency 1 --requests 30
docker compose exec app python scripts/load_test.py --config baseline --concurrency 4 --requests 30
docker compose exec app python scripts/load_test.py --config baseline --concurrency 8 --requests 30
```

Скрипт делает отдельный прогрев, использует фиксированную смесь запросов, измеряет TTFT по первому непустому `token` SSE и полную длительность, сохраняет исходные измерения, p50/p95, success rate и throughput в `reports/load/`. Для малой выборки p95 является приблизительной оценкой.

## Трассировка и артефакты

FastAPI автоматически инструментируется OpenTelemetry; события истории, RAG, шагов LLM, usage, инструментов, ошибок и отмен также сохраняются в `trace_events` PostgreSQL и экспортируются в Jaeger через OTLP gRPC. Токены доступа и API-ключи в trace details не записываются. `scripts/export_traces.py` выгружает JSONL:

```powershell
docker compose exec app python scripts/export_traces.py --output reports/traces/export.jsonl
```

DeepSeek stream включает `usage`; если провайдер не вернул usage, точные токены/стоимость в трассе отсутствуют. Стоимость не выдумывается: тариф и дата должны быть указаны в отчёте отдельно. Текущая конфигурация записывает token usage. Для расчёта стоимости можно задать в `.env` `DEEPSEEK_INPUT_PRICE_PER_MILLION_USD` и `DEEPSEEK_OUTPUT_PRICE_PER_MILLION_USD` по тарифу DeepSeek на дату эксперимента; если значения не заданы, `estimated_cost_usd` остаётся `null`.

## Команды Make

| Команда | Действие |
|---|---|
| `make up` | Создать `.env` из шаблона при необходимости и собрать/запустить сервисы |
| `make health` | Проверить контейнеры, API и Qdrant |
| `make seed` | Идемпотентно загрузить пользователей, аккаунты, статусы и документы |
| `make index` | Seed + переиндексация знаний и памяти |
| `make test` | Проверить fixture data и запустить автоматические тесты без платных LLM-запросов |
| `make eval CONFIG=baseline` | Два прогона eval-набора с настоящей моделью |
| `make load CONFIG=baseline CONCURRENCY=4` | 30 запросов при заданном параллелизме |
| `make down` | Остановить контейнеры, сохранив volumes |
| `make clean` | Удалить volumes PostgreSQL/Qdrant этого Compose-проекта (необратимо) |

## Ограничения, которые нужно отразить в отчёте

- In-process lock сериализует одновременные запросы к одному session_id в одном процессе Uvicorn; для нескольких worker/реплик нужен PostgreSQL advisory lock или распределённая блокировка.
- `health.llm= configured` проверяет наличие ключа, а не доступность модели и квоту. Реальная проверка происходит во время запроса.
- Автоматический eval runner проверяет структурированные результаты, источники, инструменты и базовые факты; смысловую поддержку утверждений, все side effects и запрещённые эффекты нужно дополнительно сверять с БД/трассами и вручную оценивать минимум 12 ответов.
- Поведение ошибок провайдера можно покрывать unit/integration mock-ами; платный live load test не запускается автоматически.
- Сервис использует один процесс API по умолчанию. Горизонтальное масштабирование требует распределённой блокировки и отдельной политики admission control.

Полный отчёт заполняется по [reports/REPORT_TEMPLATE.md](reports/REPORT_TEMPLATE.md). Не записывай в отчёт результаты измерений, пока соответствующие команды действительно не выполнены.
