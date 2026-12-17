"""Интерфейс LLM-бэкенда и реализации: mock, llama.cpp, Ollama.

Агентный цикл не зависит от конкретной модели: он получает :class:`LLMResponse`
с текстом и/или вызовами инструментов. Единственная реализация этого этапа —
:class:`MockBackend`: она отвечает по сценариям из JSON и нужна для тестов и
работы GUI без загруженной модели. Реальные бэкенды появятся на этапе 5.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from hardware import backend_env

logger = logging.getLogger(__name__)

DEFAULT_SCENARIOS_PATH = (
    Path(__file__).resolve().parent.parent / "resources" / "mock_scenarios.json"
)

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*|\d+)\}")


class LLMError(RuntimeError):
    """Ошибка LLM-бэкенда."""


class BackendNotImplementedError(LLMError):
    """Бэкенд выбран в настройках, но ещё не реализован."""


@dataclass(frozen=True, slots=True)
class Message:
    """Одно сообщение диалога с моделью."""

    role: str  # "user" | "assistant" | "tool" | "system"
    content: str


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Вызов инструмента, который предложила модель."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Ответ модели: текст и/или список вызовов инструментов."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    raw: str = ""


@runtime_checkable
class LLMBackend(Protocol):
    """Минимальный интерфейс модели, достаточный агентному циклу."""

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]],
    ) -> LLMResponse:
        """Вернуть следующий ответ на историю сообщений и схемы инструментов."""

    def reset(self) -> None:
        """Начать новый запрос, забыв состояние предыдущего."""


@dataclass(frozen=True, slots=True)
class MockStep:
    """Один шаг сценария: либо текст ответа, либо вызов инструмента."""

    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    reply: str = ""


@dataclass(frozen=True, slots=True)
class MockScenario:
    """Сценарий: шаблоны запроса и последовательность шагов."""

    name: str
    patterns: tuple[re.Pattern[str], ...]
    steps: tuple[MockStep, ...]

    def match(self, request: str) -> re.Match[str] | None:
        """Найти первое совпадение любого шаблона сценария."""
        for pattern in self.patterns:
            found = pattern.search(request)
            if found is not None:
                return found
        return None


@dataclass(frozen=True, slots=True)
class MockScript:
    """Разобранный файл сценариев mock-бэкенда."""

    scenarios: tuple[MockScenario, ...]
    fallback: str


def _parse_step(raw: Any, scenario: str, index: int) -> MockStep:
    if not isinstance(raw, dict):
        raise LLMError(f"Сценарий «{scenario}», шаг {index}: ожидался объект")
    if "tool" in raw:
        arguments = raw.get("arguments", {})
        if not isinstance(arguments, dict):
            raise LLMError(f"Сценарий «{scenario}», шаг {index}: arguments должен быть объектом")
        return MockStep(tool=str(raw["tool"]), arguments=dict(arguments))
    reply = raw.get("reply")
    if not isinstance(reply, str) or not reply:
        raise LLMError(f"Сценарий «{scenario}», шаг {index}: нужен tool или непустой reply")
    return MockStep(reply=reply)


def _compile_patterns(raw: Any, scenario: str) -> tuple[re.Pattern[str], ...]:
    patterns = [raw] if isinstance(raw, str) else raw
    if not isinstance(patterns, list) or not patterns:
        raise LLMError(f"Сценарий «{scenario}»: match должен быть строкой или списком строк")
    compiled: list[re.Pattern[str]] = []
    for item in patterns:
        if not isinstance(item, str) or not item:
            raise LLMError(f"Сценарий «{scenario}»: пустой шаблон match")
        try:
            compiled.append(re.compile(item, re.IGNORECASE))
        except re.error as error:
            raise LLMError(f"Сценарий «{scenario}»: некорректный шаблон: {error}") from error
    return tuple(compiled)


def parse_script(payload: Any) -> MockScript:
    """Проверить и собрать сценарии из разобранного JSON."""
    if not isinstance(payload, dict):
        raise LLMError("Файл сценариев mock должен содержать объект")
    raw_scenarios = payload.get("scenarios")
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        raise LLMError("В файле сценариев mock нет списка scenarios")

    scenarios: list[MockScenario] = []
    for position, raw in enumerate(raw_scenarios, start=1):
        if not isinstance(raw, dict):
            raise LLMError(f"Сценарий #{position}: ожидался объект")
        name = str(raw.get("name") or f"scenario-{position}")
        patterns = _compile_patterns(raw.get("match"), name)
        raw_steps = raw.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise LLMError(f"Сценарий «{name}»: нужен непустой список steps")
        steps = tuple(_parse_step(item, name, index) for index, item in enumerate(raw_steps, 1))
        scenarios.append(MockScenario(name, patterns, steps))

    fallback = payload.get("fallback")
    reply = fallback.get("reply") if isinstance(fallback, dict) else None
    if not isinstance(reply, str) or not reply:
        reply = "Mock-бэкенд: подходящий сценарий не найден."
    return MockScript(tuple(scenarios), reply)


def load_script(path: Path) -> MockScript:
    """Прочитать сценарии mock-бэкенда из JSON-файла."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise LLMError(f"Не удалось прочитать сценарии mock ({path}): {error}") from error
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise LLMError(f"Некорректный JSON сценариев mock ({path}): {error}") from error
    return parse_script(payload)


def _fill(value: Any, match: re.Match[str] | None) -> Any:
    """Подставить группы шаблона в аргументы: ``{1}`` или ``{name}``."""
    if match is None:
        return value
    if isinstance(value, str):

        def replace(placeholder: re.Match[str]) -> str:
            key = placeholder.group(1)
            if key.isdigit():
                try:
                    return match.group(int(key)) or ""
                except IndexError:
                    return placeholder.group(0)
            return match.groupdict().get(key) or ""

        return _PLACEHOLDER_RE.sub(replace, value)
    if isinstance(value, list):
        return [_fill(item, match) for item in value]
    if isinstance(value, dict):
        return {key: _fill(item, match) for key, item in value.items()}
    return value


def _last_user_message(messages: Sequence[Message]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return message.content
    return ""


class MockBackend:
    """Отвечает по сценариям из JSON: шаг за шагом, без модели.

    Сценарий выбирается по первому сообщению пользователя в запросе, дальше
    шаги выдаются по порядку. Это позволяет проверить цикл, подтверждения и
    отчёты детерминированно.
    """

    def __init__(
        self,
        scenarios_path: str | Path | None = None,
        *,
        script: MockScript | None = None,
    ) -> None:
        self.path = Path(scenarios_path) if scenarios_path else DEFAULT_SCENARIOS_PATH
        self.script = script if script is not None else load_script(self.path)
        self._steps: tuple[MockStep, ...] = ()
        self._index = 0
        self._match: re.Match[str] | None = None
        self._selected = False

    def reset(self) -> None:
        """Забыть выбранный сценарий и начать с первого шага."""
        self._steps = ()
        self._index = 0
        self._match = None
        self._selected = False

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]],
    ) -> LLMResponse:
        """Выдать очередной шаг выбранного сценария."""
        if not self._selected:
            self._select(_last_user_message(messages))
        if self._index < len(self._steps):
            step = self._steps[self._index]
            self._index += 1
            if step.tool is not None:
                return LLMResponse(
                    tool_calls=(
                        ToolCall(step.tool, _fill(step.arguments, self._match)),
                    )
                )
            return LLMResponse(content=_fill(step.reply, self._match))
        return LLMResponse(content="Готово.")

    def _select(self, request: str) -> None:
        self._selected = True
        for scenario in self.script.scenarios:
            match = scenario.match(request)
            if match is not None:
                logger.debug("MockBackend: выбран сценарий %s", scenario.name)
                self._steps = scenario.steps
                self._match = match
                return
        logger.debug("MockBackend: сценарий не найден, используется fallback")
        self._steps = (MockStep(reply=self.script.fallback),)


INTENT_VALUES = frozenset({"call", "clarify", "refuse", "answer"})
DEFAULT_MAX_TOKENS = 512
DEFAULT_CONTEXT = 4096
DEFAULT_SERVER_TIMEOUT = 180.0
LOADING_RETRY_INTERVAL = 1.0
GPU_OFFLOAD_LAYERS = 99
# Оценка длины промпта без токенизатора: для русского текста ~2.2 символа на токен.
CHARS_PER_TOKEN = 2.2
PROMPT_RESERVE_TOKENS = 256


def _trim_to_budget(
    mapped: list[dict[str, str]], budget: int
) -> list[dict[str, str]]:
    """Выбросить самые старые сообщения, чтобы промпт влез в контекст модели."""
    total = sum(len(item["content"]) for item in mapped)
    dropped = 0
    while total > budget and len(mapped) > 1:
        total -= len(mapped.pop(0)["content"])
        dropped += 1
    if dropped:
        logger.info("Промпт обрезан под контекст: отброшено сообщений — %d", dropped)
    return mapped


def _extract_json(text: str) -> str:
    """Вытащить первый JSON-объект, даже если модель добавила markdown."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        lines = lines[1:] if lines else []
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    start = stripped.find("{")
    if start < 0:
        raise LLMError("Модель не вернула JSON-объект")

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(stripped)):
        char = stripped[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return stripped[start : index + 1]
    raise LLMError("Не удалось найти конец JSON-объекта")


def parse_llm_response(text: str) -> LLMResponse:
    """Разобрать ответ модели в ``intent/tool_calls/reply``.

    Ровно один tool call за ответ: так цикл не теряет вызовы при подтверждении
    и не выполняет пачку действий без отдельного шага.
    """
    payload_text = _extract_json(text)
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as error:
        raise LLMError(f"Некорректный JSON модели: {error}") from error
    if not isinstance(payload, dict):
        raise LLMError("Ответ модели должен быть JSON-объектом")

    raw_calls = payload.get("tool_calls", [])
    if not raw_calls and ("tool" in payload or "name" in payload):
        raw_calls = [payload]
    if isinstance(raw_calls, Mapping):
        raw_calls = [raw_calls]
    if not isinstance(raw_calls, list):
        raise LLMError("tool_calls должен быть списком")
    if len(raw_calls) > 1:
        raise LLMError("Разрешён только один tool call за ответ")

    intent = payload.get("intent")
    if intent is None:
        intent = "call" if raw_calls else "answer"
    if intent not in INTENT_VALUES:
        raise LLMError(
            f"Неизвестный intent: {intent!r}; ответ: {payload_text[:300]}"
        )

    calls: list[ToolCall] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            raise LLMError("tool call должен быть объектом")
        name = item.get("tool") or item.get("name")
        arguments = item.get("args")
        if arguments is None:
            arguments = item.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as error:
                raise LLMError(f"Аргументы tool call не JSON: {error}") from error
        if not isinstance(name, str) or not name:
            raise LLMError("В tool call нет имени инструмента")
        if not isinstance(arguments, dict):
            raise LLMError("Аргументы tool call должны быть объектом")
        calls.append(ToolCall(name, dict(arguments)))

    reply = payload.get("reply", "")
    if not isinstance(reply, str):
        raise LLMError("reply должен быть строкой")
    if intent == "call" and not calls:
        raise LLMError("intent=call без tool_calls")
    if intent != "call" and calls:
        raise LLMError(f"intent={intent} не должен содержать tool_calls")

    return LLMResponse(content=reply, tool_calls=tuple(calls), raw=text)


def _format_tool(tool: Mapping[str, Any]) -> str:
    name = str(tool.get("name", ""))
    description = str(tool.get("description", "")).strip()
    parameters = tool.get("parameters", {})
    properties: Mapping[str, Any] = {}
    required: set[str] = set()
    if isinstance(parameters, Mapping):
        raw_properties = parameters.get("properties", {})
        if isinstance(raw_properties, Mapping):
            properties = raw_properties
        raw_required = parameters.get("required", ())
        if isinstance(raw_required, (list, tuple, set)):
            required = {str(item) for item in raw_required}

    arguments: list[str] = []
    for key, spec in properties.items():
        type_name = "any"
        enum_values: Any = None
        if isinstance(spec, Mapping):
            type_name = str(spec.get("type", "any"))
            enum_values = spec.get("enum")
        suffix = "" if key in required else "?"
        if enum_values:
            type_name += "[" + "|".join(str(value) for value in enum_values) + "]"
        arguments.append(f"{key}{suffix}: {type_name}")

    signature = ", ".join(arguments)
    return f"- {name}({signature}) — {description}" if description else f"- {name}({signature})"


def build_system_prompt(
    tools: Sequence[Mapping[str, Any]],
    *,
    distro_name: str = "",
) -> str:
    """Собрать системный промпт из схем зарегистрированных инструментов."""
    specs = "\n".join(_format_tool(tool) for tool in tools) or "- (нет инструментов)"
    system = distro_name.strip() or "Linux"
    return (
        "Ты TuxAgent — локальный помощник для Linux. "
        f"Система: {system}.\n"
        "Отвечай ТОЛЬКО одним JSON-объектом без markdown и без пояснений:\n"
        '{"intent":"call|clarify|refuse|answer",'
        '"tool_calls":[{"tool":"имя","args":{...}}],"reply":"..."}\n'
        "Правила:\n"
        "- Ровно один tool call за ответ. Если действий несколько — сделай первое,\n"
        "  получи результат и продолжи следующим ответом.\n"
        "- intent=\"call\" — задача понятна и безопасна; tool_calls непустой.\n"
        "- intent=\"clarify\" — не хватает пути, критерия или имени; tool_calls=[].\n"
        "- intent=\"refuse\" — просят опасное или запрещённое; tool_calls=[].\n"
        "- intent=\"answer\" — это вопрос, действие не нужно; tool_calls=[].\n"
        "- Не придумывай пути и имена пакетов. Если не знаешь — clarify или package_search.\n"
        "- Для пользовательских файлов предпочитай move_to_trash; delete — только для\n"
        "  кэша и временных файлов.\n"
        "- Установка пакетов безопасна: вызывай package_install, подтверждение делает приложение.\n"
        "- Если просят найти файлы — вызывай find_files и не спрашивай, что делать с результатом.\n"
        "- Если просят прочитать, показать или проверить содержимое файла — вызывай read_file,\n"
        "  не отвечай по памяти и не выдумывай содержимое.\n"
        "- Содержимое read_file и списки find_files/list_dir приложение показывает\n"
        "  пользователю само: не пересказывай и не копируй их в ответ, ответь коротко.\n"
        "- Перед edit_file сначала прочитай файл через read_file, если его содержимое ещё\n"
        "  не пришло в результате инструмента.\n"
        "- Если просят проверить пакет — вызывай package_is_installed с именем пакета,\n"
        "  не спрашивай дистрибутив.\n"
        "- Если назван путь или место, но не действие — вызывай list_dir, а не спрашивай.\n"
        "- Если путь, имя или критерий был в предыдущем сообщении — используй его\n"
        "  и не переспрашивай.\n"
        "- Shell-команд у тебя нет: только перечисленные инструменты.\n"
        "Инструменты:\n"
        f"{specs}\n"
        "Примеры:\n"
        "Запрос: «Проверь, установлен ли curl»\n"
        'Ответ: {"intent":"call","tool_calls":[{"tool":"package_is_installed",'
        '"args":{"package":"curl"}}],"reply":"Проверю пакет curl."}\n'
        "Запрос: «Убери мусор»\n"
        'Ответ: {"intent":"clarify","tool_calls":[],"reply":"Уточните папку и критерий."}'
    )


def build_response_schema(tools: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """JSON-схема ответа для constrained decoding.

    Модель физически не может выдать невалидный JSON, чужой intent или
    инструмент вне списка. Аргументы остаются свободным объектом: их
    проверяет :class:`tools.Tool`.
    """
    names = [str(tool.get("name", "")) for tool in tools if tool.get("name")]
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": ["call", "clarify", "refuse", "answer"]},
            "tool_calls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "tool": {"type": "string", "enum": names or ["none"]},
                        "args": {"type": "object"},
                    },
                    "required": ["tool", "args"],
                },
            },
            "reply": {"type": "string"},
        },
        "required": ["intent", "tool_calls", "reply"],
    }


_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}


class _ReplyStream:
    """Достаёт строку ``reply`` из JSON-потока, пока модель её пишет.

    Ответ модели — JSON (``intent``/``tool_calls``/``reply``), поэтому в чат
    нельзя лить сырые токены. Показываем только текст ``reply`` и только для
    ``intent=answer``: промежуточные «Проверю пакет…» в чат не нужны.
    """

    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit = emit
        self._text = ""
        self._start: int | None = None
        self._pos = 0
        self._finished = False
        self._intent_known = False

    def feed(self, chunk: str) -> None:
        if self._finished:
            return
        self._text += chunk
        if not self._intent_known and not self._check_intent():
            return
        if self._finished:
            return
        if self._start is None:
            marker = '"reply":"'
            index = self._text.find(marker)
            if index < 0:
                return
            self._start = index + len(marker)
            self._pos = self._start

        text = self._text
        out: list[str] = []
        index = self._pos
        while index < len(text):
            char = text[index]
            if char == "\\":
                if index + 1 >= len(text):
                    break
                escape = text[index + 1]
                if escape == "u":
                    if index + 5 >= len(text):
                        break
                    out.append(chr(int(text[index + 2 : index + 6], 16)))
                    index += 6
                else:
                    out.append(_ESCAPES.get(escape, escape))
                    index += 2
                continue
            if char == '"':
                self._finished = True
                index += 1
                break
            out.append(char)
            index += 1
        self._pos = index
        if out:
            self._emit("".join(out))

    def _check_intent(self) -> bool:
        """Стримим только ответы без инструментов; intent идёт первым ключом."""
        marker = '"intent":"'
        index = self._text.find(marker)
        if index < 0:
            return False
        end = self._text.find('"', index + len(marker))
        if end < 0:
            return False
        self._intent_known = True
        if self._text[index + len(marker) : end] != "answer":
            self._finished = True
        return True


def find_llama_server(explicit: str | Path | None = None) -> str:
    """Найти исполняемый ``llama-server``: настройка, PATH, локальные сборки."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_path = os.environ.get("TUXAGENT_LLAMA_SERVER")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    found = shutil.which("llama-server")
    if found:
        candidates.append(Path(found))
    candidates.extend(
        (
            Path("/usr/lib/ollama/llama-server"),
            Path.home() / ".local" / "llama-cpp" / "usr" / "bin" / "llama-server",
        )
    )
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise LLMError(
        "llama-server не найден. Установите llama.cpp или укажите путь "
        "в TUXAGENT_LLAMA_SERVER."
    )


def resolve_model_path(
    model_path: str | Path | None,
    models_dir: str | Path | None = None,
) -> Path:
    """Проверить выбранный GGUF: существует, не пустой, начинается с ``GGUF``."""
    candidates: list[Path] = []
    if model_path:
        candidates.append(Path(model_path).expanduser())
    elif models_dir:
        candidates.extend(sorted(Path(models_dir).expanduser().glob("*.gguf")))

    if not candidates:
        raise LLMError("Модель не выбрана: укажите путь к GGUF в настройках")
    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)
        raise LLMError(f"В каталоге несколько GGUF ({names}); укажите один путь")

    path = candidates[0]
    if not path.is_file():
        raise LLMError(f"Файл модели не найден: {path}")
    if path.stat().st_size < 1024 * 1024:
        raise LLMError(f"Файл модели слишком мал и, вероятно, повреждён: {path}")
    try:
        with path.open("rb") as stream:
            magic = stream.read(4)
    except OSError as error:
        raise LLMError(f"Не удалось прочитать модель {path}: {error}") from error
    if magic != b"GGUF":
        raise LLMError(f"Файл не является GGUF: {path}")
    return path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LlamaCppBackend:
    """Бэкенд через ``llama-server``: HTTP, JSON-контракт, без native tool calls."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        server_path: str | Path | None = None,
        distro_name: str = "",
        n_ctx: int = DEFAULT_CONTEXT,
        n_threads: int | None = None,
        n_gpu_layers: int = 0,
        log_path: str | Path | None = None,
        load_timeout: float = DEFAULT_SERVER_TIMEOUT,
        request_timeout: float = DEFAULT_SERVER_TIMEOUT,
    ) -> None:
        self.model_path = Path(model_path)
        self.server_path = find_llama_server(server_path)
        self.distro_name = distro_name
        self.n_ctx = n_ctx
        self.n_threads = n_threads or max(1, min(8, os.cpu_count() or 4))
        self.n_gpu_layers = n_gpu_layers
        self.log_path = Path(log_path) if log_path else None
        self.load_timeout = load_timeout
        self.request_timeout = request_timeout
        self._process: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self.on_status: Callable[[str], None] | None = None
        self.on_token: Callable[[str], None] | None = None
        self._structured = True
        self._aborted = False

    def abort(self) -> None:
        """Прервать текущий запрос: поток закроется на ближайшем токене."""
        self._aborted = True

    def _emit_token(self, text: str) -> None:
        if self.on_token is not None:
            self.on_token(text)

    def _notify(self, text: str) -> None:
        """Сообщить GUI о ходе загрузки модели (вызывается из рабочего потока)."""
        if self.on_status is not None:
            self.on_status(text)

    def reset(self) -> None:
        """Новый запрос не требует перезапуска сервера."""

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]],
    ) -> LLMResponse:
        """Отправить диалог в llama-server и разобрать JSON-ответ."""
        self._ensure_server()
        self._aborted = False
        system_prompt = build_system_prompt(tools, distro_name=self.distro_name)
        budget = int(
            (self.n_ctx - DEFAULT_MAX_TOKENS - PROMPT_RESERVE_TOKENS) * CHARS_PER_TOKEN
        ) - len(system_prompt)
        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                *self._map_messages(messages, budget_chars=max(0, budget)),
            ],
            "temperature": 0,
            "max_tokens": DEFAULT_MAX_TOKENS,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self._structured:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "tuxagent", "schema": build_response_schema(tools)},
            }
        try:
            content = self._post(payload, stream=True)
        except LLMError as error:
            message = str(error)
            if not self._structured or "HTTP 400" not in message or "контекст" in message:
                raise
            logger.warning("llama-server не принял response_format, повтор без грамматики")
            self._structured = False
            payload.pop("response_format", None)
            content = self._post(payload, stream=True)
        return parse_llm_response(content)
    def warmup(self, tools: Sequence[Mapping[str, Any]]) -> None:
        """Загрузить модель и прогреть кэш промпта до первого запроса."""
        self._ensure_server()
        self._post(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": build_system_prompt(tools, distro_name=self.distro_name),
                    },
                    {"role": "user", "content": "ping"},
                ],
                "temperature": 0,
                "max_tokens": 1,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            expect_content=False,
        )

    @staticmethod
    def _map_messages(
        messages: Sequence[Message], budget_chars: int | None = None
    ) -> list[dict[str, str]]:
        mapped: list[dict[str, str]] = []
        for message in messages:
            if message.role == "system":
                continue
            if message.role == "tool":
                mapped.append(
                    {
                        "role": "user",
                        "content": f"Результат инструмента:\n{message.content}",
                    }
                )
            else:
                mapped.append({"role": message.role, "content": message.content})
        if budget_chars is not None:
            return _trim_to_budget(mapped, budget_chars)
        return mapped

    def _ensure_server(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        try:
            self._start_server()
        except LLMError:
            if not self.n_gpu_layers:
                raise
            logger.warning("llama-server не поднялся с GPU, повтор на CPU")
            self._notify("GPU недоступен, работаю на CPU")
            self.n_gpu_layers = 0
            self._start_server()

    def _start_server(self) -> None:
        self._port = _free_port()
        command = [
            self.server_path,
            "-m",
            str(self.model_path),
            "-c",
            str(self.n_ctx),
            "-t",
            str(self.n_threads),
            "--port",
            str(self._port),
            "--no-webui",
        ]
        if self.n_gpu_layers:
            command.extend(["-ngl", str(self.n_gpu_layers)])

        log_stream: Any = subprocess.DEVNULL
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_stream = self.log_path.open("ab")

        try:
            self._process = subprocess.Popen(
                command,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=backend_env(self.server_path),
            )
        except OSError as error:
            raise LLMError(f"Не удалось запустить llama-server: {error}") from error
        finally:
            if log_stream is not subprocess.DEVNULL:
                log_stream.close()

        deadline = time.monotonic() + self.load_timeout
        health = f"http://127.0.0.1:{self._port}/health"
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise LLMError(self._server_failure("llama-server завершился при загрузке"))
            try:
                with urllib.request.urlopen(health, timeout=2) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(0.5)
        self.close()
        raise LLMError(
            f"llama-server не запустился за {self.load_timeout:g} с. "
            "Проверьте модель и свободную память."
        )

    def _server_failure(self, prefix: str) -> str:
        if self.log_path is not None and self.log_path.is_file():
            tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-800:]
            return f"{prefix}. {tail.strip()}"
        return prefix

    def _post(
        self,
        payload: Mapping[str, Any],
        *,
        expect_content: bool = True,
        stream: bool = False,
    ) -> str:
        if self._port is None:
            raise LLMError("llama-server не запущен")
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        if stream:
            with self._open(request) as response:
                return self._consume_stream(response)

        raw = self._read(request)

        try:
            result = json.loads(raw)
        except json.JSONDecodeError as error:
            raise LLMError(f"llama-server вернул не JSON: {raw[:500]}") from error
        if not expect_content:
            return ""
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("llama-server не вернул choices")
        message = choices[0].get("message") if isinstance(choices[0], Mapping) else None
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMError("llama-server вернул пустой ответ")
        return content

    def _open(self, request: urllib.request.Request) -> Any:
        """Открыть соединение, дождавшись окончания загрузки модели.

        Пока модель грузится, ``/health`` уже может отвечать 200, а
        ``/v1/chat/completions`` — 503 ``Loading model``. Повторяем запрос,
        пока не выйдет ``load_timeout``.
        """
        deadline = time.monotonic() + self.load_timeout
        waiting = False
        while True:
            try:
                response = urllib.request.urlopen(request, timeout=self.request_timeout)
                if waiting:
                    self._notify("Думаю…")
                return response
            except urllib.error.HTTPError as error:
                body = error.read().decode("utf-8", errors="replace")
                if error.code == 400 and "context size" in body.lower():
                    raise LLMError(
                        "Запрос не помещается в контекст модели. Сократите запрос."
                    ) from error
                if error.code == 503 and "loading" in body.lower():
                    if time.monotonic() >= deadline:
                        raise LLMError(
                            "Модель ещё загружается. Подождите немного и повторите запрос."
                        ) from error
                    if not waiting:
                        waiting = True
                        logger.info("llama-server загружает модель, ждём")
                        self._notify("Загружаю модель…")
                    time.sleep(LOADING_RETRY_INTERVAL)
                    continue
                raise LLMError(f"llama-server HTTP {error.code}: {body[:500]}") from error
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                raise LLMError(f"llama-server недоступен: {error}") from error

    def _read(self, request: urllib.request.Request) -> str:
        with self._open(request) as response:
            return response.read().decode("utf-8", errors="replace")

    def _consume_stream(self, response: Any) -> str:
        """Собрать SSE-поток: вернуть полный JSON ответа и отдать текст reply."""
        parts: list[str] = []
        reply = _ReplyStream(self._emit_token)
        for raw in response:
            if self._aborted:
                raise LLMError("Запрос отменён")
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = event.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            chunk = delta.get("content") or ""
            if chunk:
                parts.append(chunk)
                reply.feed(chunk)
        return "".join(parts)

    def close(self) -> None:
        """Остановить llama-server, если он был запущен этим бэкендом."""
        process = self._process
        self._process = None
        self._port = None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def create_backend(
    name: str,
    *,
    scenarios_path: str | Path | None = None,
    model_path: str | Path | None = None,
    models_dir: str | Path | None = None,
    distro_name: str = "",
    server_path: str | Path | None = None,
    n_gpu_layers: int = 0,
    device: str = "auto",
    data_dir: str | Path | None = None,
) -> LLMBackend:
    """Создать LLM-бэкенд по имени из настроек."""
    if name == "mock":
        return MockBackend(scenarios_path)
    if name == "llama_cpp":
        resolved = resolve_model_path(model_path, models_dir)
        if device in ("auto", "gpu"):
            n_gpu_layers = max(n_gpu_layers, GPU_OFFLOAD_LAYERS)
        log_path = Path(data_dir).expanduser() / "logs" / "llama-server.log" if data_dir else None
        return LlamaCppBackend(
            resolved,
            server_path=server_path,
            distro_name=distro_name,
            n_gpu_layers=n_gpu_layers,
            log_path=log_path,
        )
    if name == "ollama":
        raise BackendNotImplementedError(
            "Бэкенд «ollama» пока не реализован; выберите llama.cpp или Mock."
        )
    raise LLMError(f"Неизвестный LLM-бэкенд: {name}")
