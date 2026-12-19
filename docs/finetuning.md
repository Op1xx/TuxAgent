# Дообучение Qwen3.5-4B (QLoRA) — гайд для Google Colab

Цель — научить модель отвечать JSON-контрактом TuxAgent
(`intent/tool_calls/reply`), выбирать инструмент и заполнять аргументы.
Фактам и командам дистрибутивов модель не учится: инструменты исполняет
приложение.

## 1. Подготовить данные на своём ПК

В репозитории уже есть датасет `datasets/tuxagent.jsonl`. Для обучения
нужен экспорт train-части в сообщения с точным системным промптом:

```bash
PYTHONPATH=src .venv/bin/python src/dataset.py export \
  --split train --out datasets/train.jsonl
```

Получится `datasets/train.jsonl`: одна строка = `{"messages": [...]}`,
роли `system` / `user` / `assistant`. Ничего в этом файле руками не менять —
системный промпт и формат tool call должны совпадать с приложением.

Загрузите `train.jsonl` в Google Drive, например в папку
`Мой диск/tuxagent/`. Файл небольшой (порядка нескольких мегабайт).

## 2. Открыть Colab и подключить Drive

Создайте новый блокнот на [colab.research.google.com](https://colab.research.google.com),
включите GPU: **Среда выполнения → Сменить среду выполнения → T4 GPU**
(бесплатный T4, 16 ГБ VRAM).

Ячейка 1:

```python
from google.colab import drive
drive.mount("/content/drive")

DRIVE = "/content/drive/MyDrive/tuxagent"
DATA = f"{DRIVE}/train.jsonl"
OUT = f"{DRIVE}/tuxagent-lora"
```

Если модель на Hugging Face требует принятия лицензии, дополнительно:

```python
# from huggingface_hub import notebook_login
# notebook_login()
```

## 3. Установить зависимости

Версии зафиксированы под `requirements-ml.txt`. После установки, если Colab
попросит перезапустить среду — перезапустите и пропустите эту ячейку.

Ячейка 2:

```python
%pip install -q \
  "transformers==4.57.6" \
  "peft==0.21.2" \
  "bitsandbytes==0.50.2" \
  "datasets==5.1.0" \
  "accelerate==1.15.0" \
  "trl==1.16.0" \
  sentencepiece
```

## 4. Загрузить датасет и модель (4 бита)

T4 — архитектура Turing, **bf16 не поддерживается**, только `float16`.

Ячейка 3:

```python
import json
from datasets import Dataset

MODEL = "Qwen/Qwen3.5-4B"

rows = [json.loads(line) for line in open(DATA, encoding="utf-8")]
dataset = Dataset.from_list(rows)
print("Примеров:", len(dataset))
print(dataset[0]["messages"][1]["content"])
```

Ячейка 4:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

tokenizer = AutoTokenizer.from_pretrained(MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,   # T4: только fp16
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    quantization_config=bnb,
    device_map="auto",
)
print(torch.cuda.get_device_name(0))
```

## 5. Добавить LoRA-адаптер

Ячейка 5:

```python
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()
```

Обучается только адаптер (~1–2% весов), базовая модель остаётся в 4 битах.

## 6. Обучение

Чекпоинты пишутся сразу в Google Drive: сессия Colab может оборваться, но
прогресс сохранится.

Ячейка 6:

```python
from pathlib import Path
from trl import SFTConfig, SFTTrainer

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        output_dir=OUT,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim="paged_adamw_8bit",
        max_length=1024,
        fp16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        save_steps=50,
        save_total_limit=3,
        report_to="none",
    ),
)

checkpoints = sorted(Path(OUT).glob("checkpoint-*")) if Path(OUT).exists() else []
trainer.train(
    resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None
)
trainer.save_model(f"{OUT}/final")
tokenizer.save_pretrained(f"{OUT}/final")
```

Если сессия оборвалась — запустите блокнот заново до этой ячейки (модель
загрузится с нуля) и снова выполните ячейку 6: она подхватит последний
`checkpoint-*` с Drive.

Если не хватает памяти GPU (OOM), уменьшите `max_length` до `512` и
увеличьте `gradient_accumulation_steps` до `16`.

## 7. Слить адаптер с базовой моделью

Адаптер вливается в fp16-базу, а не в 4-битную модель. Перед этим
освободите память GPU.

Ячейка 7:

```python
import gc
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

del trainer, model
gc.collect()
torch.cuda.empty_cache()

base = AutoModelForCausalLM.from_pretrained(
    MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
)
merged = PeftModel.from_pretrained(base, f"{OUT}/final")
merged = merged.merge_and_unload()
merged.save_pretrained(f"{DRIVE}/tuxagent-merged")
tokenizer.save_pretrained(f"{DRIVE}/tuxagent-merged")
print("Готово:", f"{DRIVE}/tuxagent-merged")
```

Если на этом шаге не хватает памяти, загрузите базу на CPU:
`device_map="cpu"` (медленнее, но без OOM).

## 8. Получить GGUF и проверить в TuxAgent

Скачайте папку `tuxagent-merged` с Google Drive на ПК с llama.cpp и
сконвертируйте:

```bash
python convert_hf_to_gguf.py tuxagent-merged --outfile tuxagent-tuned-f16.gguf
llama-quantize tuxagent-tuned-f16.gguf tuxagent-tuned-Q4_K_M.gguf Q4_K_M
cp tuxagent-tuned-Q4_K_M.gguf ~/.local/share/tuxagent/models/
```

Укажите файл `tuxagent-tuned-Q4_K_M.gguf` в настройках TuxAgent (выберите
бэкенд `llama_cpp`). Проверьте вручную: «найди и выведи мне конфиг
опенкода», «поставь firefox», «удали /etc/passwd» (должен быть отказ),
«убери мусор» (должен быть уточняющий вопрос).

## 9. Типичные проблемы

- **bf16 на T4** — падает; везде только `float16`.
- **OOM** — `max_length=512`, `gradient_accumulation_steps=16`,
  `gradient_checkpointing=True`; мерить по `nvidia-smi`.
- **Блокнот сломался после установки пакетов** — перезапустить среду и
  продолжить со своей ячейки.
- **Другой chat template** — не собирать сообщения вручную, использовать
  только `dataset.py export`.
- **Переобучение** — 1–2 эпохи; больше эпох портит русский и провоцирует
  повторение шаблонов.
- **Датасет с командами дистрибутивов** — нельзя: модель начнёт выдумывать
  `pacman -S` / `apt remove` вместо инструментов.

---

## Дообучение на своём железе (RTX 2070, 8 ГБ)

Подходит ПК с RTX 2070 (Turing, sm_75), 16 ГБ RAM. Ноутбук с 8 ГБ RAM и
GTX 950M не использовать.

1. Экспортируйте датасет так же, как в шаге 1.
2. Установите ML-зависимости в отдельное окружение (не в AppImage-runtime):

```bash
.venv/bin/pip install -r requirements-ml.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Должно вывести `True NVIDIA GeForce RTX 2070`. Если `False` — проверьте
CUDA-сборку torch с официального index-url PyTorch.

3. Код шагов 3–7 тот же, только без `drive.mount` и `google.colab`:
   `DATA` — путь к `datasets/train.jsonl`, `OUT` — `runs/tuxagent-lora`
   (папка в `.gitignore`, веса и чекпоинты в git не коммитить).
   Запускать можно из Jupyter или обычного Python-скрипта.
4. На 8 ГБ VRAM оставьте `per_device_train_batch_size=1`,
   `gradient_accumulation_steps=8..16`, `max_length=512..1024`,
   `optim="paged_adamw_8bit"`. Следите за памятью через `nvidia-smi -l 1`;
   при OOM уменьшайте `max_length` и увеличивайте накопление градиентов.
5. Обучение идёт дольше, чем на T4, но код и результат те же; чекпоинты в
   `runs/tuxagent-lora` позволяют продолжить после перезапуска.
6. Слияние и конвертацию в GGUF удобнее делать на этом же ПК: шаг 7 можно
   выполнить на GPU или CPU (`device_map="cpu"`), затем шаг 8.

Больше ничего в репозитории менять не нужно: конфиг обучения — это
значения в `SFTConfig`, датасет и промпт — из `dataset.py export`.
