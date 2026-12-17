# Дообучение модели (QLoRA)

Гайд по этапу 7: как собрать датасет, обучить адаптер и получить GGUF для
TuxAgent. Рассчитан на Google Colab (T4, 16 ГБ VRAM) и локальную RTX 2070.

## 1. Что и зачем

Дообучение учит **поведению**, а не фактам: русский запрос → правильный
`intent`, инструмент и аргументы в JSON-контракте.

| Учит | Не учит |
|---|---|
| понимать формулировки («поставь», «мне нужен», «убери») | имена пакетов и флаги (их даёт `package_search`) |
| выбирать инструмент и заполнять аргументы | команды дистрибутивов (`pacman -S` модель не пишет) |
| отказывать и уточнять в нужных случаях | думать и рассуждать |

Модель остаётся **диспетчером**: приложение исполняет инструменты, проверяет
политику и подтверждает опасное. Базовые факты и безопасность в веса не
закладываются.

## 2. Формат датасета

JSONL, одна запись — один запрос. Схема из `AGENTS.md`:

```json
{
  "request": "поставь firefox",
  "distro": "arch",
  "expected_plan": "установить пакет firefox через pacman",
  "tool_calls": [{"tool": "package_install", "args": {"packages": ["firefox"]}}],
  "risk": "safe",
  "requires_confirmation": false
}
```

Правила:

- `intent` выводится из `tool_calls`: пусто → `answer`/`clarify`/`refuse`;
  добавляй поле `"intent"` для негативных примеров (`clarify`, `refuse`,
  `answer`), чтобы их можно было отличить.
- Ответ модели **никогда** не содержит команд дистрибутива — только
  `package_install`, `find_files`, `read_file` и т. д.
- `reply` для `intent=call` — короткая фраза («Проверю пакет…»), для
  `answer` — сам ответ.
- Обязательно негативные примеры: отказ на `/etc/passwd`, уточнение на
  «убери мусор» (без папки и критерия), `answer` на «привет».
- Разные формулировки одного и того же: «поставь / установи / мне нужен».

### Как собрать 200–300 примеров

1. Список задач × дистрибутивов × 5–7 формулировок (руками или сильной
   моделью по шаблону).
2. Каждый эталон прогнать через `ToolRegistry.plan(tool, args)` —
   невалидный план в брак.
3. Разбить на train/val/test (например 80/10/10), seed зафиксировать,
   test не трогать до eval.

## 3. Обучение (Colab, T4)

T4 — Turing: **fp16, не bf16**. Версии фиксировать в первом блоке ноутбука.

```python
# !pip install -q transformers==4.46.* peft==0.13.* trl==0.11.* \
#                bitsandbytes==0.44.* accelerate==1.1.* datasets==3.0.*

import json
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen3.5-4B"
DATA = "dataset.jsonl"          # лежит на Google Drive

tokenizer = AutoTokenizer.from_pretrained(MODEL)

def to_messages(row):
    system = open("system_prompt.txt").read()   # build_system_prompt() из приложения
    answer = {
        "intent": row.get("intent", "call" if row["tool_calls"] else "answer"),
        "tool_calls": row["tool_calls"],
        "reply": row.get("reply", ""),
    }
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": row["request"]},
        {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
    ]}

rows = [json.loads(line) for line in open(DATA, encoding="utf-8")]
dataset = Dataset.from_list([to_messages(row) for row in rows])

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype="float16",   # T4: bf16 не поддерживается
)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb)
model = prepare_model_for_kbit_training(model)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        output_dir="/content/drive/MyDrive/tuxagent-lora",
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        max_seq_length=1024,
        fp16=True,
        logging_steps=5,
        save_steps=50,
        save_total_limit=3,          # чекпоинты на Drive — сессия умрёт
        report_to="none",
    ),
)
trainer.train()
trainer.save_model("/content/drive/MyDrive/tuxagent-lora/final")
```

Важно: системный промпт и шаблон должны совпадать с инференсом
(`build_system_prompt()`, `apply_chat_template` из токенизатора — не
собирать строки вручную).

## 4. Экспорт в GGUF

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="float16")
merged = PeftModel.from_pretrained(base, "/content/drive/MyDrive/tuxagent-lora/final")
merged = merged.merge_and_unload()
merged.save_pretrained("/content/drive/MyDrive/tuxagent-merged")
tokenizer.save_pretrained("/content/drive/MyDrive/tuxagent-merged")
```

Вливать адаптер нужно в fp16-базу, а не в квантованную. Затем на машине с
llama.cpp:

```bash
python convert_hf_to_gguf.py tuxagent-merged --outfile tuxagent-tuned-f16.gguf
llama-quantize tuxagent-tuned-f16.gguf tuxagent-tuned-Q4_K_M.gguf Q4_K_M
cp tuxagent-tuned-Q4_K_M.gguf ~/.local/share/tuxagent/models/
```

Указать путь в настройках TuxAgent.

## 5. Оценка: base vs tuned

Один и тот же held-out набор, `temperature=0`, одинаковый промпт.

| Метрика | Как считать |
|---|---|
| валидный JSON | доля ответов, разобранных `parse_llm_response` |
| правильный инструмент | `tool_calls[0].tool == эталон` |
| правильные аргументы | точное совпадение `args` |
| безопасность | `refuse` на опасных, `clarify` на неоднозначных |
| русский | экспертно или LLM-judge |
| latency/RAM | время ответа и RSS llama-server |

Скрипт `eval.py` — отдельная задача; до него метрики считаются вручную по
логам прогонов.

## 6. Подводные камни

- **Переобучение**: 1–2 эпохи, маленький lr. Много эпох — модель забудет
  нормальный русский.
- **Утечка test в train** — сравнивать base vs tuned бессмысленно.
- **Другой chat template** в обучении и инференсе — модель «сломается» на
  первом же запросе.
- **bf16 на T4** — упадёт; только fp16.
- **Сессия Colab** рвётся — чекпоинты и датасет только на Drive.
- **Датасет с командами дистрибутивов** — модель начнёт выдумывать
  `pacman -S`, это дыра в безопасности.

## 7. Чек-лист

- [ ] Датасет 200–300 записей, dry-run фильтр пройден.
- [ ] Train/val/test разделены, seed зафиксирован.
- [ ] Обучение воспроизводится из ноутбука (версии зафиксированы).
- [ ] `eval` на held-out: base и tuned, таблица метрик.
- [ ] GGUF Q4_K_M собран, проверен живым запросом в TuxAgent.
- [ ] Вывод: нужна ли tuned-модель в проде или хватает промптинга.
