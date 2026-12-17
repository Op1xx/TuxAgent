"""Тесты интерфейса LLM и mock-бэкенда со сценариями из JSON."""

from __future__ import annotations

import json
import urllib.error
from io import BytesIO
from pathlib import Path

import pytest

import llm
from llm import (
    DEFAULT_SCENARIOS_PATH,
    BackendNotImplementedError,
    LlamaCppBackend,
    LLMError,
    Message,
    MockBackend,
    build_system_prompt,
    create_backend,
    load_script,
    parse_llm_response,
    parse_script,
    resolve_model_path,
)

SCENARIO_PAYLOAD = {
    "version": 1,
    "fallback": {"reply": "Сценарий не найден."},
    "scenarios": [
        {
            "name": "install",
            "match": "поставь (?P<package>[\\w.+-]+)",
            "steps": [
                {
                    "tool": "package_install",
                    "arguments": {"packages": ["{package}"]},
                },
                {"reply": "Пакет {package} установлен."},
            ],
        }
    ],
}


def _write(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / "scenarios.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_shipped_scenarios_are_valid() -> None:
    script = load_script(DEFAULT_SCENARIOS_PATH)

    names = {scenario.name for scenario in script.scenarios}
    assert {"list-dir", "find-files", "install-package", "delete-file"} <= names
    assert all(scenario.steps for scenario in script.scenarios)
    assert script.fallback


def test_mock_backend_returns_steps_and_substitutes_groups(tmp_path: Path) -> None:
    backend = MockBackend(_write(tmp_path, SCENARIO_PAYLOAD))
    messages = [Message("user", "поставь firefox")]

    first = backend.complete(messages, [])
    second = backend.complete(messages, [])
    third = backend.complete(messages, [])

    assert first.tool_calls[0].name == "package_install"
    assert first.tool_calls[0].arguments == {"packages": ["firefox"]}
    assert second.content == "Пакет firefox установлен."
    assert second.tool_calls == ()
    assert third.content == "Готово."


def test_mock_backend_reset_starts_over(tmp_path: Path) -> None:
    backend = MockBackend(_write(tmp_path, SCENARIO_PAYLOAD))
    messages = [Message("user", "поставь firefox")]

    backend.complete(messages, [])
    backend.reset()
    again = backend.complete([Message("user", "поставь vlc")], [])

    assert again.tool_calls[0].arguments == {"packages": ["vlc"]}


def test_mock_backend_falls_back_when_nothing_matches(tmp_path: Path) -> None:
    backend = MockBackend(_write(tmp_path, SCENARIO_PAYLOAD))

    response = backend.complete([Message("user", "привет")], [])

    assert response.content == "Сценарий не найден."
    assert response.tool_calls == ()


def test_mock_backend_supports_numeric_groups(tmp_path: Path) -> None:
    payload = {
        "scenarios": [
            {
                "name": "two",
                "match": "(\\w+)-(\\w+)",
                "steps": [
                    {
                        "tool": "record",
                        "arguments": {"first": "{1}", "second": "{2}"},
                    }
                ],
            }
        ]
    }
    backend = MockBackend(_write(tmp_path, payload))

    response = backend.complete([Message("user", "a-b")], [])

    assert response.tool_calls[0].arguments == {"first": "a", "second": "b"}


def test_match_can_be_a_list_of_patterns(tmp_path: Path) -> None:
    payload = {
        "scenarios": [
            {
                "name": "multi",
                "match": ["покажи (?P<path>\\S+)", "что в (?P<path>\\S+)"],
                "steps": [{"tool": "list_dir", "arguments": {"path": "{path}"}}],
            }
        ]
    }
    backend = MockBackend(_write(tmp_path, payload))

    response = backend.complete([Message("user", "что в /tmp")], [])

    assert response.tool_calls[0].arguments == {"path": "/tmp"}


def test_script_errors_are_reported(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{broken", encoding="utf-8")
    with pytest.raises(LLMError, match="Некорректный JSON"):
        load_script(broken)

    with pytest.raises(LLMError, match="нет списка scenarios"):
        parse_script({"fallback": {"reply": "x"}})

    with pytest.raises(LLMError, match="нужен tool или непустой reply"):
        parse_script({"scenarios": [{"name": "x", "match": "x", "steps": [{}]}]})


def test_create_backend_selects_implementations(tmp_path: Path) -> None:
    backend = create_backend("mock", scenarios_path=_write(tmp_path, SCENARIO_PAYLOAD))

    assert isinstance(backend, MockBackend)
    with pytest.raises(LLMError, match="Модель не выбрана"):
        create_backend("llama_cpp")
    with pytest.raises(BackendNotImplementedError, match="ollama"):
        create_backend("ollama")
    with pytest.raises(LLMError, match="Неизвестный"):
        create_backend("gpt")


def test_parse_llm_response_reads_contract_and_strips_fence() -> None:
    response = parse_llm_response(
        '```json\n{"intent":"call","tool_calls":[{"tool":"mkdir",'
        '"args":{"path":"~/x"}}],"reply":"Создаю."}\n```'
    )

    assert response.content == "Создаю."
    assert response.tool_calls[0].name == "mkdir"
    assert response.tool_calls[0].arguments == {"path": "~/x"}
    assert "mkdir" in response.raw


def test_parse_llm_response_rejects_multiple_calls() -> None:
    text = (
        '{"intent":"call","tool_calls":['
        '{"tool":"mkdir","args":{"path":"~/a"}},'
        '{"tool":"mkdir","args":{"path":"~/b"}}],"reply":"x"}'
    )
    with pytest.raises(LLMError, match="только один"):
        parse_llm_response(text)


def test_parse_llm_response_rejects_call_without_tools() -> None:
    with pytest.raises(LLMError, match="intent=call без tool_calls"):
        parse_llm_response('{"intent":"call","tool_calls":[],"reply":"x"}')

    with pytest.raises(LLMError, match="не должен содержать"):
        parse_llm_response(
            '{"intent":"clarify","tool_calls":[{"tool":"mkdir","args":{}}],"reply":"x"}'
        )


def test_build_system_prompt_lists_tools_and_rules() -> None:
    tools = [
        {
            "name": "find_files",
            "description": "Найти файлы.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        }
    ]

    prompt = build_system_prompt(tools, distro_name="Arch Linux (pacman)")

    assert "Arch Linux (pacman)" in prompt
    assert "- find_files(path: string)" in prompt
    assert "Ровно один tool call" in prompt
    assert "find_files и не спрашивай" in prompt


def test_resolve_model_path_validates_gguf(tmp_path: Path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF" + b"\0" * (1024 * 1024))

    assert resolve_model_path(model) == model

    with pytest.raises(LLMError, match="Модель не выбрана"):
        resolve_model_path(None)

    broken = tmp_path / "broken.gguf"
    broken.write_bytes(b"not-a-model")
    with pytest.raises(LLMError, match="слишком мал"):
        resolve_model_path(broken)

    fake = tmp_path / "fake.gguf"
    fake.write_bytes(b"NOPE" + b"\0" * (1024 * 1024))
    with pytest.raises(LLMError, match="не является GGUF"):
        resolve_model_path(fake)


def _llama_backend(load_timeout: float = 5.0) -> LlamaCppBackend:
    """Бэкенд без запуска llama-server: нужен только HTTP-разбор."""
    backend = object.__new__(LlamaCppBackend)
    backend.load_timeout = load_timeout
    backend.request_timeout = 1.0
    backend.on_status = None
    return backend


class _Response:
    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def test_llama_backend_waits_while_model_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = [
        urllib.error.HTTPError(
            "http://127.0.0.1/",
            503,
            "Service Unavailable",
            {},
            BytesIO(b'{"error":{"message":"Loading model"}}'),
        ),
        _Response('{"choices":[{"message":{"content":"ok"}}]}'),
    ]
    statuses: list[str] = []

    def fake_urlopen(*args: object, **kwargs: object) -> _Response:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(llm.time, "sleep", lambda _seconds: None)
    backend = _llama_backend()
    backend.on_status = statuses.append

    raw = backend._read(llm.urllib.request.Request("http://127.0.0.1/"))

    assert "ok" in raw
    assert statuses == ["Загружаю модель…", "Думаю…"]


def test_llama_backend_reports_model_still_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(*args: object, **kwargs: object) -> _Response:
        raise urllib.error.HTTPError(
            "http://127.0.0.1/",
            503,
            "Service Unavailable",
            {},
            BytesIO(b'{"error":{"message":"Loading model"}}'),
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(llm.time, "sleep", lambda _seconds: None)
    backend = _llama_backend(load_timeout=0.0)

    with pytest.raises(LLMError, match="ещё загружается"):
        backend._read(llm.urllib.request.Request("http://127.0.0.1/"))


def test_map_messages_drops_oldest_to_fit_context() -> None:
    messages = [Message("user", "x" * 1000) for _ in range(5)]
    messages.append(Message("user", "последний"))

    mapped = LlamaCppBackend._map_messages(messages, budget_chars=1500)

    assert mapped[-1]["content"] == "последний"
    assert len(mapped) < len(messages)


def test_create_backend_maps_device_to_gpu_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF" + b"\0" * (1024 * 1024))
    monkeypatch.setattr(llm, "find_llama_server", lambda explicit=None: "/bin/true")

    auto = create_backend("llama_cpp", model_path=model, device="auto")
    cpu = create_backend("llama_cpp", model_path=model, device="cpu")

    assert auto.n_gpu_layers == llm.GPU_OFFLOAD_LAYERS
    assert cpu.n_gpu_layers == 0


def test_reply_stream_emits_only_answer_text() -> None:
    chunks: list[str] = []
    stream = llm._ReplyStream(chunks.append)

    for part in (
        '{"intent":"answer","tool',
        'calls":[],"reply":"Прив',
        'ет, \\"мир\\"!"}',
    ):
        stream.feed(part)

    assert "".join(chunks) == 'Привет, "мир"!'


def test_reply_stream_ignores_tool_calls() -> None:
    chunks: list[str] = []
    stream = llm._ReplyStream(chunks.append)

    stream.feed('{"intent":"call","tool_calls":[{"tool":"mkdir","args":{}}],"reply":"Создам."}')

    assert chunks == []


def test_consume_stream_accumulates_and_streams() -> None:
    backend = _llama_backend()
    tokens: list[str] = []
    backend.on_token = tokens.append
    backend._aborted = False
    lines = [
        b'data: {"choices":[{"delta":{"content":"{\\"intent\\":\\"answer\\","}}]}\n',
        b'data: {"choices":[{"delta":{"content":"\\"tool_calls\\":[],\\"reply\\":\\"ok\\"}"}}]}\n',
        b"data: [DONE]\n",
    ]

    result = backend._consume_stream(lines)

    assert "ok" in result
    assert "".join(tokens) == "ok"


def test_consume_stream_aborts() -> None:
    backend = _llama_backend()
    backend._aborted = True

    with pytest.raises(LLMError, match="отменён"):
        backend._consume_stream([b"data: {}\n"])
