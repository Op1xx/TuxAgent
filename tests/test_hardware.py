"""Тесты калькулятора памяти: RAM, VRAM и KV-кэш из метаданных GGUF."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

import hardware
from hardware import GB, check_devices, estimate, kv_cache_bytes, read_ram


def write_gguf(path: Path, pairs: list[tuple[str, int, int]]) -> Path:
    """Минимальный GGUF с метаданными и без тензоров."""

    def u32(value: int) -> bytes:
        return struct.pack("<I", value)

    def u64(value: int) -> bytes:
        return struct.pack("<Q", value)

    def string(value: str) -> bytes:
        raw = value.encode("utf-8")
        return u64(len(raw)) + raw

    body = b"".join(
        string(key) + u32(value_type) + u32(value) for key, value_type, value in pairs
    )
    path.write_bytes(b"GGUF" + u32(3) + u64(0) + u64(len(pairs)) + body)
    return path


def test_read_ram() -> None:
    total, available = read_ram()

    assert total > 0
    assert 0 < available <= total


def test_kv_cache_bytes_from_metadata(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "model.gguf",
        [
            ("qwen.block_count", 4, 32),
            ("qwen.attention.head_count", 4, 32),
            ("qwen.attention.head_count_kv", 4, 8),
            ("qwen.embedding_length", 4, 2560),
        ],
    )

    # K и V, fp16: n_ctx * layers * kv_heads * head_dim * 2 * 2.
    assert kv_cache_bytes(model, 100) == 100 * 32 * 8 * 80 * 4


def test_kv_cache_bytes_ignores_broken_file(tmp_path: Path) -> None:
    broken = tmp_path / "broken.gguf"
    broken.write_bytes(b"NOPE")

    assert kv_cache_bytes(broken, 4096) == 0


def test_estimate_includes_overhead(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "model.gguf",
        [("qwen.block_count", 4, 32), ("qwen.embedding_length", 4, 2560)],
    )

    result = estimate(model, 4096)

    assert result.model_bytes == model.stat().st_size
    assert result.kv_bytes > 0
    assert result.total_bytes > result.model_bytes + result.kv_bytes


def test_check_devices_without_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = write_gguf(tmp_path / "model.gguf", [("qwen.block_count", 4, 32)])
    monkeypatch.setattr(hardware, "read_ram", lambda: (8 * GB, 8 * GB))
    monkeypatch.setattr(hardware, "list_devices", lambda server_path=None: [])

    statuses = {status.key: status for status in check_devices(model, 4096)}

    assert statuses["cpu"].available
    assert not statuses["gpu"].available
    assert "CUDA" in statuses["gpu"].reason


def test_check_devices_when_ram_is_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = write_gguf(tmp_path / "model.gguf", [("qwen.block_count", 4, 32)])
    model.write_bytes(model.read_bytes() + b"\0" * (2 * GB))
    monkeypatch.setattr(hardware, "read_ram", lambda: (8 * GB, 512 * 1024 * 1024))
    monkeypatch.setattr(hardware, "list_devices", lambda server_path=None: [])

    statuses = {status.key: status for status in check_devices(model, 4096)}

    assert not statuses["cpu"].available
    assert "свободно" in statuses["cpu"].reason


def test_check_devices_without_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hardware, "read_ram", lambda: (8 * GB, 8 * GB))
    monkeypatch.setattr(hardware, "list_devices", lambda server_path=None: [])

    statuses = {status.key: status for status in check_devices(None, 4096)}

    assert statuses["cpu"].available
    assert not statuses["gpu"].available


def test_backend_env_finds_cuda_next_to_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GGML_BACKEND_PATH", raising=False)
    server = tmp_path / "llama-server"
    server.write_text("", encoding="utf-8")
    cuda_dir = tmp_path / "cuda_v13"
    cuda_dir.mkdir()
    library = cuda_dir / "libggml-cuda.so"
    library.write_text("", encoding="utf-8")

    env = hardware.backend_env(server)

    assert env["GGML_BACKEND_PATH"] == str(library)


def test_backend_env_keeps_explicit_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GGML_BACKEND_PATH", "/custom/libggml-cuda.so")

    env = hardware.backend_env(tmp_path / "llama-server")

    assert env["GGML_BACKEND_PATH"] == "/custom/libggml-cuda.so"
