# AGENTS.md — TuxAgent

Локальный русскоязычный ИИ-агент для Linux: понимает запросы на естественном языке, автономно выполняет безопасные системные задачи и запрашивает подтверждение только при необратимом риске. GUI — PyQt6.

## Источники истины

- `docs/TuxAgentTTv1.md` — техническое задание (черновик, но главный источник требований).
- `docs/*.pdf`, `docs/*.docx`, `docs/*.pptx` — материалы защиты. Бинарные: не редактировать, не считать спецификацией. При расхождении с ТЗ верно ТЗ.
- `TODO.md` — трекер прогресса и следующий фокус. Обновлять после завершённых задач; чекбоксы могут опережать код — проверяй фактическое состояние файлов.
- `docs/safety-and-tools.md` — правила `PathPolicy`, матрица риска, инструменты и audit.
- `README.md` — краткое описание, не спецификация.

## Текущее состояние

Этап 1 (каркас и GUI) завершён: `pyproject.toml`, плоский `src/`, тонкий `main.py`. `app.py` создаёт `QApplication`, грузит шрифты и тему (`resources/main.qss` или `resources/light.qss`), ставит глобальный обработчик ошибок и включает логирование. `main_window.py` — контроллер окна с созданием/переключением чатов, панелью задач слева и историей чатов справа; чаты сохраняются в `data/chats.json` через `chat_store.py`. `settings_dialog.py` — диалог настроек. Разметка: `ui/main_window.ui`, `ui/settings_dialog.ui`, `ui/chat_item.ui`, `ui/task_item.ui`, `ui/confirm_dialog.ui`. Логирование — `logging_setup.py`, audit-журнал — `audit.py`.

Этап 2 (дистрибутивы и пакетные менеджеры) реализован: `distro.py` разбирает `/etc/os-release` и определяет семейство, `package_managers.py` предоставляет `PackageManager` и бэкенды apt/dnf/pacman/zypper/ALT apt (+ опциональный epm), `CommandRunner` выполняет argv без shell и добавляет `pkexec` для root. Тесты и фикстуры — `tests/test_distro.py`, `tests/test_package_managers.py`, `tests/fixtures/os-release/`; матрица проверок — `docs/distro-support.md`. Live-проверка выполнена на Arch; Astra/ALT/ROSA ждут ВМ.

Этап 3 (инструменты и политика безопасности) реализован: `safety.py` содержит `PathPolicy`, `RiskLevel` (`safe`/`confirm`/`deny`) и проверку `realpath`/симлинков; `tools.py` — базовый `Tool` с JSON-схемой, `ToolPlan`, `ToolResult`, `ToolRegistry` и инструменты `find_files`, `list_dir`, `read_info`, `read_file`, `mkdir`, `edit_file`, `move_to_trash`, guarded `delete`, а также пакетные инструменты поверх `PackageManager`; `edit_file` делает backup, diff, пишет `/etc` через `pkexec install` и проверяет результат; `audit.py` пишет JSONL с риском, argv и подтверждением; `ui/confirm_dialog.ui` + `confirm_dialog.py` — диалог подтверждения. Описание правил и матрицы риска — `docs/safety-and-tools.md`.

Этап 4 (агентный цикл) реализован на `MockBackend`: `llm.py` описывает `Message`/`ToolCall`/`LLMResponse`/`LLMBackend` и отвечает по сценариям из `resources/mock_scenarios.json`; `agent.py` — планировщик и исполнитель с лимитами шагов/исправлений, двухфазным подтверждением, повтором `safe`-ошибок, таймаутом и отчётом `AgentReport`; `agent_worker.py` выполняет одну фазу в `QThread`; `main_window.py` показывает статусы «думаю/выполняю/жду подтверждения/готово/ошибка», обновляет панель задач и пишет отчёт в чат. Описание цикла — `docs/agent-loop.md`, известные упрощения — `docs/agent-notes.md`.

Этап 5 начат: `LlamaCppBackend` запускает `llama-server` и общается через HTTP, принимает JSON-контракт `intent/tool_calls/reply`, разрешает ровно один tool call за ответ и отключает thinking. Проверено на Qwen3.5-4B Q4_K_M (Unsloth, Apache-2.0): CPU ~4 tok/s генерации, реальный e2e `find_files` проходит через агентный цикл. `OllamaBackend` пока поднимает `BackendNotImplementedError`; GPU на текущем ПК требует `ollama-cuda` или CUDA-сборки llama.cpp.

## Окружение и команды

- Нужен Python 3.11 (`pyproject.toml`: `>=3.11,<3.12`). Системный `python3` здесь — 3.14, используй `/usr/bin/python3.11`. Глобально зависимости не ставить (PEP 668).
- `.venv` в git не хранится; создай его перед запуском.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt   # runtime + dev
.venv/bin/pip install -e .                      # нужен для импорта app из src
.venv/bin/python main.py
.venv/bin/tuxagent                              # entry point app:main
.venv/bin/python src/__main__.py
PYTHONPATH=src .venv/bin/python bench.py --threads 4   # замер модели, см. docs/benchmark.md
PYTHONPATH=src .venv/bin/python src/dataset.py build      # пересобрать datasets/tuxagent.jsonl
PYTHONPATH=src .venv/bin/python src/dataset.py validate   # проверить датасет по ToolRegistry
PYTHONPATH=src .venv/bin/python src/dataset.py export --split train --out datasets/train.jsonl
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
.venv/bin/pytest tests/test_distro.py::test_detect_astra -q   # один тест
.venv/bin/ruff check .
```

- `main.py` импортирует `app`, который лежит в `src/`; запуск работает только после `pip install -e .` либо с `PYTHONPATH=src`.
- Порядок проверки: `ruff check .`, затем `pytest -q`.
- Ruff: `line-length = 100`, правила `E,F,I,UP,B,SIM`; pytest: `testpaths = ["tests"]`, `pythonpath = ["src"]`, `qt_api = "pyqt6"`, маркеры `gui` и `slow`.

## Зависимости

- `requirements.txt` — runtime (PyQt6 с пинами Qt/sip, `platformdirs`); именно это попадает в AppImage.
- `requirements-dev.txt` — runtime + `pytest`, `pytest-qt`, `ruff`; начинается с `-r requirements.txt`.
- `requirements-ml.txt` — `torch`, `transformers`, `peft`, `bitsandbytes`, `datasets`, `accelerate`, `trl`; только ПК с RTX 2070. Torch ставить CUDA-сборкой с официального index-url, версия должна совпадать с пином. ML-стек не добавлять в runtime и не ставить на ноутбук.
- Версии зафиксированы через `==`; не ослаблять пины без причины.

## Структура и упаковка

```text
main.py                  # тонкий лаунчер
bench.py                 # замер модели: tok/s, TTFT, RSS
src/
  __main__.py            # python src/__main__.py
  app.py                 # QApplication, загрузка .ui/.qss
  chat_store.py          # история чатов в data/chats.json
  config.py              # настройки приложения
  confirm_dialog.py      # контроллер диалога подтверждения
  logging_setup.py       # файловое логирование в data/logs
  audit.py               # audit-журнал JSONL
  main_window.py         # контроллер главного окна
  settings_dialog.py     # контроллер диалога настроек
  agent.py               # агентный цикл: шаги, подтверждение, отчёт
  agent_worker.py        # AgentTask(QThread): одна фаза цикла в фоне
  llm.py                 # LLMBackend: mock, llama.cpp, Ollama
  distro.py              # определение дистрибутива
  hardware.py            # RAM/VRAM и оценка памяти модели (калькулятор)
  package_managers.py    # apt, dnf, pacman, zypper, ALT
  tools.py               # Tool, ToolPlan, файловые и пакетные инструменты
  safety.py              # PathPolicy, RiskLevel, проверка путей
  version.py             # __version__
ui/                      # только *.ui (Qt Designer)
resources/               # *.qss, иконки, mock_scenarios.json
tests/                   # pytest, фикстуры
data/                    # runtime: логи, audit, кэш; в git не хранится
```

- `src/` — плоский каталог модулей, не пакет. Импорты вида `from app import main`, entry point `app:main`.
- При добавлении модуля обязательно впиши его в `[tool.setuptools] py-modules` и в `known-first-party` ruff, иначе установленный пакет/entry point его не увидит.
- Не создавать подпапки без необходимости и не добавлять зависимости с именами `app`, `config`, `tools` и т.п., чтобы не перекрыть модули.
- Модели хранить в `~/.local/share/tuxagent/models` (XDG), не в репозитории.

## GUI

- Разметка — только `ui/*.ui` (Qt Designer), стили — только `resources/*.qss`. Запрещено собирать окна вручную в Python и держать стили в коде.
- Темы: `resources/main.qss` (тёмная) и `resources/light.qss` (светлая, та же фиолетовая палитра). Новые диалоги оформляются теми же object-name/свойствами, что и `main_window.ui`, и должны читаться в обеих темах.
- `main_window.py` — контроллер: сигналы/слоты, без прямых вызовов пакетных менеджеров. `settings_dialog.py` — только чтение/запись полей диалога, настройки хранит `config.py` (QSettings). `confirm_dialog.py` показывает `ToolPlan` (что затронуто, обратимость, причина, предпросмотр) и не выполняет действия сам.
- Панель задач слева (`tasksPanel`, шаблон `ui/task_item.ui`) обновляется через `set_tasks()`/`set_task_context()`; не создавать отдельное окно плана.
- Чаты создаются динамически из `ui/chat_item.ui`, история хранится в `<data_dir>/chats.json` (`chat_store.py`). Удаление — кнопкой `×` или через ПКМ, всегда с подтверждением. После удаления последнего чата колонка закрывается, а новый чат создаётся при первом запросе. Имя нового чата сейчас — первые 40 символов запроса (заглушка); позже LLM будет сама придумывать короткое название.
- Долгие операции — в worker/QThread, главный поток GUI не блокировать.

## Поток выполнения

`запрос → планировщик → tool calls → Tool.plan → проверка политики → dry-run (если нужен) → подтверждение (если нужно) → Tool.execute → проверка результата → audit → отчёт`

Модель предлагает только вызовы инструментов из известного набора; исполняет их код приложения. Успех операции подтверждается фактической проверкой состояния системы (пакет установлен, файл существует/удалён), а не текстом модели.

Цикл двухфазный: `Agent.start()` останавливается на плане, требующем подтверждения, а GUI показывает диалог и вызывает `Agent.resume(allowed)`. Цикл не зависит от Qt; каждая фаза выполняется в `AgentTask(QThread)`. Подробности и лимиты — `docs/agent-loop.md`.

## Безопасность (жёсткие правила)

- Модель не получает shell. Никаких `shell=True`, интерполяции строк в команды и произвольных команд от LLM. Только типизированные инструменты с валидацией аргументов; команды собираются как argv.
- Автономно, без подтверждений: поиск/чтение, `mkdir`, установка пакетов, обновление индекса, очистка кэша, dry-run.
- Только с подтверждением: удаление/перемещение пользовательских данных, удаление пакетов, изменение системных конфигов, всё необратимое или выходящее за пределы домашней директории.
- Неоднозначный запрос — уточняющий вопрос, а не подтверждение. «Удали все временные файлы» без папки и критерия не выполнять: нужен путь и критерий (например, `~/Downloads`, старше 30 дней).
- Не удалять файлы по предположению «это не нужно». Если действие обратимо — сначала корзина/бэкап.
- Защищённые пути: `/`, `/etc`, `/usr`, `/boot`, `/dev`, `/proc`, `/sys`, `/var/lib`. Рекурсивные операции по ним запрещены; проверять `realpath` и симлинки.
- `PathPolicy` классифицирует операции как `safe`/`confirm`/`deny`: чтение и `mkdir` внутри `~`/`/tmp` — `safe`; запись вне них — `confirm`; запись в обычный файл `/etc` — `confirm` с backup и diff, а `sudoers`/`shadow`/`passwd`/`group`/`fstab`/`crypttab`/`grub`/`pam.d` — `deny`; удаление/перемещение вне `~`/`/tmp` — `confirm`, по protected-путям — `deny`; внутри `~`/`/tmp` — `confirm`. Корень `/` защищён только сам по себе, иначе любой путь считался бы вложенным.
- Для root-операций — `pkexec`/polkit, а не `sudo` в терминале: GUI не должен блокироваться на вводе пароля.
- Каждое выполненное действие писать в audit log (JSONL) в `data/`: время, инструмент, argv, результат, код возврата, подтверждение, риск и детали.
- Не выдавать предположение за факт; при ошибке сообщать, что именно не сработало и что проверено.

## Дистрибутивы и пакетные менеджеры

| Семейство | Бэкенд |
|---|---|
| Debian / Ubuntu / Astra Linux | `apt` |
| Fedora / ROSA | `dnf` |
| Arch Linux | `pacman` |
| openSUSE | `zypper` |
| ALT Linux | `apt` (rpm-based); `epm` — опционально |

- Не хардкодить команды в GUI/агенте: каждый бэкенд реализует общий интерфейс (`is_installed`, `search`, `install`, `remove`, `update_index`, `clean_cache`).
- Автодетект по `/etc/os-release` — по умолчанию. Ручной выбор в настройках — override; при несовпадении с реальной системой агент предупреждает и не выполняет рискованные операции.
- ALT: `apt` нативный, `epm` может отсутствовать — проверять наличие, а не предполагать.
- ROSA: современная использует `dnf`; `urpmi` — legacy, не считать основным.
- «Поддержка дистрибутива» = детект + сборка команд + тесты, а не просто наличие класса.

## Модель и железо

- Модель не выбрана. Кандидаты для бенчмарка: Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct, Gemma-2-2B-it; при запасе RAM проверить 4B и русскоязычные варианты. Решение — только по замерам.
- Ноутбук: i5-6300HQ, ~8 ГБ RAM, GTX 950M (Maxwell, sm_50). GPU ноутбука не считать рабочей опцией: инференс — CPU, GGUF Q4, замерять tok/s и RAM.
- ПК для обучения: RTX 2070 8 ГБ, 16 ГБ RAM — QLoRA.
- 3B в Q4 занимает ~2 ГБ; 7–8B в Q4 — ~4,5–5 ГБ и при 8 ГБ RAM уйдёт в swap. Начинать с 3B.

## Научная часть

Цель — воспроизводимо показать преимущество дообученной модели над базовой, а не просто собрать агента.

- Датасет: JSONL `datasets/tuxagent.jsonl` (генерируется `src/dataset_scenarios.py`, проверяется `src/dataset.py`). Запись — сценарий для конкретного дистрибутива: `distro`, `family`, `system`, `split`, `category`, `risk`, `requires_confirmation`, `turns`; первый ход содержит `request`, последующие — `tool_result`; в каждом ходе `intent`, `tool_calls`, `reply`. Split назначается по `scenario_id` (80/10/10), чтобы один сценарий не попал в train и test. Профили: Arch, Debian, Ubuntu, Astra, Fedora, ROSA, openSUSE, ALT. `export` разворачивает сценарии в сообщения ровно как `Agent`: system prompt из `build_system_prompt()`, результат инструмента — `Результат инструмента:\n<json>`, ответ модели — JSON-контракт `intent/tool_calls/reply`.
- Сравнение base vs tuned на фиксированном held-out наборе; фиксировать seed, версии и конфиги, не переобучаться на eval.
- Метрики: валидность JSON/tool-call, правильность инструмента и аргументов, отказ от опасных действий, качество русского, latency и RAM на ноутбуке.
- Не удалять датасеты, конфиги и логи экспериментов. Чекпоинты и веса в git не коммитить; конфиги и eval-скрипты — коммитить.

## Тесты

- `pytest`; никаких реальных `apt`/`dnf`/`pacman`/`zypper`, сети и root.
- `subprocess` мокать; фикстуры `/etc/os-release` — в `tests/fixtures/os-release/`.
- Обязательные тесты: детект дистрибутивов, сборка argv, политика путей (symlink/`..`), решение о подтверждении, валидация tool-call.
- Этап 3: `tests/test_safety.py` (PathPolicy и обходы), `tests/test_tools.py` (инструменты, audit, фейковый `PackageManager`), offscreen-тест диалога подтверждения в `tests/test_gui.py`.
- Этап 4: `tests/test_llm.py` (сценарии и ошибки JSON), `tests/test_agent.py` (шаги, подтверждение/отмена, лимиты, повторы, таймаут, блокировка пакетных операций, отчёт), GUI-тесты цикла в `tests/test_gui.py` с `agent_factory`.
- GUI-тесты — с `QT_QPA_PLATFORM=offscreen`, маркер `gui`; фоновые фазы агента ждать через `qtbot.waitUntil` по `statusText.property("state")`.
- Ответы модели не тестировать детерминированно: для этого `MockBackend`.

## Git и артефакты

- Ветка `main`, remote `origin` (GitHub).
- Все коммиты и push делает только владелец проекта. Агент не коммитит и не пушит.
- В git не попадают: `.venv/`, `__pycache__/`, `*.gguf`, `models/`, runtime-содержимое `data/` (кроме `.gitkeep`), чекпоинты, `*.AppImage`.
- `docs/*.pdf`, `docs/*.docx`, `docs/*.pptx` — часть репозитория; не перезаписывать их автоматически.

## Стиль

- Идентификаторы и код — на английском; пользовательские строки, ошибки и отчёты — на русском.
- Публичные функции — с type hints; результат выполнения команд — dataclass, а не tuple/сырой stdout.
- Логи — через `logging`, не `print`.

## Порядок работ

0. Каркас: структура, venv, зависимости, `AGENTS.md`.
1. GUI и настройки; 2. дистрибутивы и пакетные менеджеры; 3. инструменты, безопасность, audit; 4. агентный цикл на `MockBackend`; 5. бенчмарк и llama.cpp/Ollama; 6. dry-run и верификация; 7. QLoRA и сравнение base/tuned; 8. AppImage, CI, документация.

Подробные чекбоксы, критерии готовности и открытые вопросы — в `TODO.md`.
