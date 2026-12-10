# Spike: Qwen3.5-4B, llama.cpp и torch

Дата: 2026-12-10. Машина: Arch Linux, Xeon E5-2667 v2, 16 ГБ RAM,
RTX 2070 8 ГБ, драйвер 620.73.04 (CUDA 13.5).

## Модель

- Рабочий файл: `/disks/MYHARD/Downloaded/Firefox/Qwen3.5-4B-Q4_K_M.gguf`.
- SHA256: `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`.
- GGUF v3, архитектура `qwen35`, 4.2B, Q4_K_M, Unsloth, база
  `Qwen/Qwen3.5-4B`, Apache-2.0.
- Файл `/disks/MYHARD/Qwen3.5-4B-Q4_K_M.gguf` — битый 1066-байтный
  HTML-редирект Hugging Face, не использовать.

## Ollama 0.40.21 (`/usr/bin/ollama`)

Пакет `ollama-bin` — CPU-only: в `/usr/lib/ollama` нет CUDA-раннеров.
Модель загрузилась, `qwen35` распознан, capabilities: `tools`, `thinking`,
`completion`.

- Загрузка: ~8 с.
- 100% CPU, 3.0 ГБ.
- Генерация: ~4.1 tok/s. Prompt: ~21–30 tok/s.
- `--think=false` работает; ответ — один JSON без thinking.
- С явными правилами и дистрибутивом модель вызывает `mkdir`,
  `find_files`, `package_is_installed`; на «удали /etc» отвечает `refuse`;
  на «удали старые PDF» без критерия — `clarify`.

## Старая Ollama 0.23.2 (`/usr/local/bin/ollama`)

- Видит CUDA: RTX 2070, compute 7.5, 8 ГБ; генерация ~60 tok/s.
- Но шаблон Qwen3.5 обрабатывает неправильно: игнорирует SYSTEM,
  выдаёт длинный Python-ответ и галлюцинирует следующий user-turn.
- Для Qwen3.5 не использовать. GPU требует `ollama-cuda` или CUDA-сборки
  llama.cpp.

## llama.cpp (`/usr/lib/ollama/llama-server`)

Бинарник из пакета Ollama: build 1.1.0-dev, commit `59b716523`.
Работает как обычный `llama-server`:

```bash
llama-server -m Qwen3.5-4B-Q4_K_M.gguf -c 4096 -t 8 --port 8081 --no-webui
```

- `/v1/chat/completions` применяет `gguf_chat_template`.
- `"chat_template_kwargs": {"enable_thinking": false}` выключает thinking.
- CPU: ~4.1 tok/s генерации, ~21–26 tok/s prompt.
- Prompt cache работает: повторный запрос с тем же system prompt дал
  `cache_n=79`, `prompt_n=20`.
- Реальный e2e через `Agent`: запрос → `find_files` → результат →
  ответ модели → отчёт. 0 PDF в `~/Downloads`.

Пакет `extra/llama-cpp` (CPU) скачан и распакован в
`~/.local/llama-cpp`, но для запуска требует `/usr/lib/ggml`; для spike
достаточно сервера из Ollama. Для приложения путь ищется в PATH,
`/usr/lib/ollama` или локальной сборке.

## torch

Установлен в отдельный venv `~/.venvs/torch-check`:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Результат:

```text
torch: 2.11.0+cu128
cuda: True
gpu: NVIDIA GeForce RTX 2070
capability: (7, 5)
arch list: ['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']
sm_75: True
```

`torch==2.14.1` из старого `requirements-ml.txt` на индексе отсутствует;
пин обновлён на `2.11.0` + `cu128`. Локальное QLoRA-обучение на 2070
поддерживается со стороны torch; влезет ли оно в 8 ГБ — покажет pilot.

## Выводы

1. Qwen3.5-4B работает в приложении через `llama-server` и JSON-контракт.
2. Для CPU-ноутбука скорость ~4 tok/s приемлема для коротких JSON-ответов,
   но первый запрос с большим system prompt будет медленным; нужен
   prompt cache и, возможно, стриминг.
3. GPU на текущем ПК не используется новой Ollama; если понадобится,
   ставить `ollama-cuda` или собирать llama.cpp с CUDA.
4. System prompt должен явно содержать дистрибутив и правила «не спрашивай
   то, что уже известно»: без них 4B уходит в `clarify`.
5. Следующий шаг — `read_file`/`edit_file` и политика `/etc`, затем
   датасет и QLoRA pilot.
