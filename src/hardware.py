"""Оценка памяти: что реально запустится на этой машине.

Калькулятор нужен, чтобы в настройках нельзя было выбрать CPU/GPU, на котором
модель не поместится. Считаем по фактам: размер GGUF, KV-кэш из метаданных
модели, свободная RAM из ``/proc/meminfo`` и VRAM из ``llama-server
--list-devices``.
"""

from __future__ import annotations

import logging
import os
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import IO

logger = logging.getLogger(__name__)

GB = 1024**3
MB = 1024**2

# llama.cpp держит в памяти не только веса и KV: буферы вычислений, токенизатор,
# страницы mmap. По замеру на Qwen3.5-4B это ~1 ГБ плюс ~10% размера весов.
OVERHEAD_BYTES = GB
OVERHEAD_MODEL_SHARE = 0.1

_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_KV_SUFFIXES = (
    ".block_count",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".embedding_length",
)


@dataclass(frozen=True)
class Device:
    """GPU-устройство из ``llama-server --list-devices``."""

    name: str
    vram_total: int
    vram_free: int


@dataclass(frozen=True)
class MemoryEstimate:
    """Сколько памяти нужно модели при заданном контексте."""

    model_bytes: int
    kv_bytes: int
    overhead_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.model_bytes + self.kv_bytes + self.overhead_bytes


@dataclass(frozen=True)
class DeviceStatus:
    """Можно ли запускать модель на устройстве и почему."""

    key: str
    available: bool
    reason: str


def format_bytes(value: int) -> str:
    return f"{value / GB:.1f} ГБ"


def read_ram() -> tuple[int, int]:
    """Вернуть (всего, доступно) в байтах; нули, если ``/proc/meminfo`` нет."""
    total = available = 0
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        return 0, 0
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            total = int(line.split()[1]) * 1024
        elif line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
    return total, available


def backend_env(server_path: str | Path | None) -> dict[str, str]:
    """Окружение для llama-server: подхватить CUDA-бэкенд, лежащий рядом.

    ``ollama-cuda`` ставит ``libggml-cuda.so`` в ``cuda_v13/`` рядом с сервером,
    но CPU-бинарник сам его не ищет. ``GGML_BACKEND_PATH`` указывает файл.
    """
    env = dict(os.environ)
    if env.get("GGML_BACKEND_PATH") or not server_path:
        return env
    base = Path(server_path).resolve().parent
    candidates = sorted(base.glob("cuda_*/libggml-cuda.so"))
    if not candidates:
        candidates = sorted(base.glob("libggml-cuda.so"))
    if candidates:
        env["GGML_BACKEND_PATH"] = str(candidates[-1])
    return env


def list_devices(server_path: str | Path | None = None) -> list[Device]:
    """GPU-устройства, которые видит llama.cpp; пустой список — GPU недоступен."""
    if not server_path:
        return []
    try:
        result = subprocess.run(
            [str(server_path), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            env=backend_env(server_path),
        )
    except (OSError, subprocess.SubprocessError) as error:
        logger.info("Не удалось получить список устройств: %s", error)
        return []

    devices: list[Device] = []
    for line in (result.stdout + result.stderr).splitlines():
        free = re.search(r"([\d.]+)\s*MiB\s+free", line, re.IGNORECASE)
        total = re.search(r"([\d.]+)\s*MiB", line, re.IGNORECASE)
        if not free or not total:
            continue
        devices.append(
            Device(
                name=line.strip(),
                vram_total=int(float(total.group(1)) * MB),
                vram_free=int(float(free.group(1)) * MB),
            )
        )
    return devices


def read_gguf_metadata(path: str | Path) -> dict[str, object]:
    """Прочитать нужные ключи метаданных GGUF, не загружая тензоры."""
    found: dict[str, object] = {}
    with Path(path).open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError("файл не GGUF")
        version = _read_u32(stream)
        if version < 2:
            raise ValueError(f"неподдерживаемая версия GGUF: {version}")
        _read_u64(stream)  # tensor_count
        kv_count = _read_u64(stream)
        for _ in range(kv_count):
            key = _read_string(stream)
            value_type = _read_u32(stream)
            value = _read_value(stream, value_type)
            if key.endswith(_KV_SUFFIXES):
                found[key] = value
            if key.startswith("tokenizer.ggml."):
                # Дальше идут токенизатор и тензорные описания — они не нужны.
                break
    return found


def kv_cache_bytes(path: str | Path, n_ctx: int) -> int:
    """Размер KV-кэша по метаданным модели; 0, если метаданные не читаются."""
    try:
        metadata = read_gguf_metadata(path)
    except (OSError, ValueError, struct.error) as error:
        logger.info("Не удалось прочитать метаданные %s: %s", path, error)
        return 0

    layers = int(_pick(metadata, ".block_count") or 0)
    heads = int(_pick(metadata, ".attention.head_count") or 1)
    kv_heads_raw = _pick(metadata, ".attention.head_count_kv")
    if isinstance(kv_heads_raw, list):
        kv_heads = max((int(item) for item in kv_heads_raw), default=heads)
    else:
        kv_heads = int(kv_heads_raw or heads)
    head_dim = int(_pick(metadata, ".attention.key_length") or 0)
    if not head_dim:
        head_dim = int(_pick(metadata, ".embedding_length") or 0) // max(heads, 1)
    if not layers or not head_dim:
        return 0
    # K и V, fp16, на каждый токен контекста.
    return n_ctx * layers * kv_heads * head_dim * 2 * 2


def estimate(model_path: str | Path, n_ctx: int) -> MemoryEstimate:
    """Оценка памяти для модели и контекста."""
    model_bytes = Path(model_path).expanduser().stat().st_size
    return MemoryEstimate(
        model_bytes=model_bytes,
        kv_bytes=kv_cache_bytes(model_path, n_ctx),
        overhead_bytes=OVERHEAD_BYTES + int(model_bytes * OVERHEAD_MODEL_SHARE),
    )


def check_devices(
    model_path: str | Path | None,
    n_ctx: int,
    *,
    server_path: str | Path | None = None,
) -> list[DeviceStatus]:
    """Проверить CPU и GPU: помещается ли модель и почему нет."""
    total_ram, available_ram = read_ram()
    if not model_path:
        reason = "модель не выбрана"
        return [DeviceStatus("cpu", True, reason), DeviceStatus("gpu", False, reason)]

    try:
        needed = estimate(model_path, n_ctx)
    except OSError as error:
        reason = f"модель недоступна: {error}"
        return [DeviceStatus("cpu", True, reason), DeviceStatus("gpu", False, reason)]

    need = needed.total_bytes
    if available_ram:
        cpu_ok = available_ram >= need
        cpu_reason = f"нужно ~{format_bytes(need)}, свободно {format_bytes(available_ram)}"
    else:
        cpu_ok = True
        cpu_reason = f"нужно ~{format_bytes(need)}, свободная RAM неизвестна"

    devices = list_devices(server_path)
    if not devices:
        where = f" ({server_path})" if server_path else ""
        gpu = DeviceStatus("gpu", False, f"нет CUDA-устройств{where}")
    else:
        best = max(devices, key=lambda device: device.vram_free)
        gpu = DeviceStatus(
            "gpu",
            best.vram_free >= need,
            f"нужно ~{format_bytes(need)}, свободно {format_bytes(best.vram_free)}",
        )

    logger.info(
        "RAM %s/%s, модель ~%s",
        format_bytes(available_ram),
        format_bytes(total_ram),
        format_bytes(need),
    )
    return [DeviceStatus("cpu", cpu_ok, cpu_reason), gpu]


def _pick(metadata: dict[str, object], suffix: str) -> object | None:
    for key, value in metadata.items():
        if key.endswith(suffix):
            return value
    return None


def _read_u32(stream: IO[bytes]) -> int:
    return struct.unpack("<I", stream.read(4))[0]


def _read_u64(stream: IO[bytes]) -> int:
    return struct.unpack("<Q", stream.read(8))[0]


def _read_string(stream: IO[bytes]) -> str:
    length = _read_u64(stream)
    return stream.read(length).decode("utf-8", errors="replace")


def _read_value(stream: IO[bytes], value_type: int) -> object:
    if value_type == 8:
        return _read_string(stream)
    if value_type == 9:
        item_type = _read_u32(stream)
        count = _read_u64(stream)
        return [_read_value(stream, item_type) for _ in range(count)]
    size = _SCALAR_SIZES.get(value_type)
    if size is None:
        raise ValueError(f"неизвестный тип GGUF: {value_type}")
    raw = stream.read(size)
    if value_type == 7:
        return bool(raw[0])
    if value_type in (6, 12):
        return struct.unpack("<f" if value_type == 6 else "<d", raw)[0]
    return int.from_bytes(raw, "little", signed=value_type in (1, 3, 5, 11))
