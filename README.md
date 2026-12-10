# model-router

Маршрутизатор задач между моделями: локальная (Ollama) → GLM → Claude Haiku / Sonnet / Opus.
Судья — Clef-flash (Cloudflare, Apache-2.0) через `/v1/systemone` Ollama. Правила решения перенесены из
[teo-nex/jev-codex-harness](https://github.com/teo-nex/jev-codex-harness) (MIT): `server/routing_policy.py`,
`integrations/jev/client.py`.

## Как устроено

- `router/server.py` — OpenAI-совместимый сервер на `http://127.0.0.1:4000/v1`. Модель `auto` спрашивает судью;
  модели `local`, `glm`, `claude-haiku|sonnet|opus` идут напрямую, без судьи.
- `router/policy.py` — каскад: задача начинается на `local`. Выше — только по уверенной подсказке судьи
  (≥ 0.90, тогда ярус с effort medium). Сомнение или сбой судьи → `local`. Признак личных данных → только `local`.
- Подъём: ответ одним словом **«выше»** (или `up`) отправляет ту же задачу на следующую ступень:
  local → glm (если есть ключ) → haiku·medium → haiku·high → sonnet·medium → sonnet·high → opus·medium → opus·high → opus·max.
  Отвергнутый ответ исполнитель следующей ступени не видит.
- Вопрос «Куда отправить?» остаётся там, где ярус исполнить нельзя: нет ключа GLM, нет каталога для Claude.
  Ответ одним словом (`local`, `sonnet`…) отправляет прошлую задачу туда.
- `router/tiers-v1.json` — действующие критерии (по трудности) и ступени каскада. `router/tiers.json` — прежние (v0),
  хранятся для сверки `bench/judge_eval.py`.
- `router/claude_bridge.py` — ярусы Claude: запуск Claude Code без окна (`claude -p --model X`) в каталоге
  проекта, по подписке. Разговор = одна сессия Claude Code (`--session-id`, затем `--resume`).
- `logs/decisions.jsonl` — каждое решение; из этого журнала пересматриваются пороги.

## Запуск

```powershell
python -m router.server
```

Переменные (`.env` в корне, не в git): `JUDGE_MODEL` (по умолчанию `clef-flash:9b`), `LOCAL_MODEL`
(`gemma4:26b`), `GLM_BASE_URL`, `GLM_API_KEY`, `GLM_MODEL`, `CLAUDE_EXE` (путь к claude.exe), `ROUTER_WORKDIR`.

## Пороги

| Порог | Значение | Род |
|---|---|---|
| уверенность подсказки судьи | 0.90 | замер 10.12.2026: 350 задач, отправлено сразу 22, точно 21, ниже нужного 1 |
| P(личные данные) → local | 0.5 | догадка |
| таймаут судьи | 15 с | догадка |

## Проверки

```powershell
python -m unittest discover -s tests
```

Опубликованные замеры моделей — [research/model-matrix.md](research/model-matrix.md).

## Результаты замеров

- [research/contest-results.html](research/contest-results.html) — полный отчёт: качество локальных моделей на 8 наборах
  inspect_evals, стабильность, скорость рядом с судьёй, лестница Claude, сверка судьи с эталоном. Собирается
  `bench/report_html.py` из логов.
- [results/](results/) — сводки без текстов задач (`bench/export_results.py`): раскладки видеопамяти, ответы судьи
  по id задачи, метки эталона, проба режимов qwen4, расход вызовов Claude.
- Сырые логи Inspect не публикуются: в них тексты задач тестовых наборов, а авторы GPQA просят не выкладывать
  вопросы открытым текстом. Воспроизвести — `bench/pipeline.py` (нужны Ollama, Docker и подписка Claude Code).
- [docs/PLAN.md](docs/PLAN.md) — план работы и решения по ходу.

Железо замеров: RTX 4090 24 ГБ, 64 ГБ ОЗУ, Windows 11, Ollama 0.40.21. Числа — с этой машины.

## Лицензия

MIT, см. [LICENSE](LICENSE). Перенесённый код jev-codex-harness — [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
