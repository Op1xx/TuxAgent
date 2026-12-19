"""Генерация, валидация и конвертация датасета TuxAgent.

Датасет — JSONL, одна строка = один сценарий для конкретного дистрибутива:

    {
      "id": "find-opencode-config-arch",
      "scenario_id": "find-opencode-config",
      "distro": "arch",
      "family": "arch",
      "system": "Arch Linux (pacman)",
      "split": "train",
      "category": "files",
      "risk": "safe",
      "requires_confirmation": false,
      "turns": [
        {"request": "...", "intent": "call",
         "tool_calls": [{"tool": "...", "args": {...}}], "reply": "..."},
        {"tool_result": {"tool": "...", "ok": true, "message": "...", "data": {}},
         "intent": "answer", "tool_calls": [], "reply": "..."}
      ]
    }

Первый ход содержит ``request``. Каждый следующий ход содержит
``tool_result`` от предыдущего вызова. Split назначается по ``scenario_id``,
поэтому один сценарий во всех дистрибутивах попадает в один и тот же split.

``to_messages()`` разворачивает запись в сообщения чата для SFT: системный
промпт строится ``build_system_prompt()``, результат инструмента — как в
``Agent`` (``Результат инструмента:\\n<json>``), ответ модели — JSON-контракт
``intent/tool_calls/reply``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from distro import DistroFamily
from llm import build_system_prompt, parse_llm_response
from package_managers import (
    AltAptPackageManager,
    AptPackageManager,
    DnfPackageManager,
    PacmanPackageManager,
    ZypperPackageManager,
)
from safety import Operation, PathPolicy, RiskLevel
from tools import EditFileTool, ToolError, ToolRegistry, default_tools

JsonObject = dict[str, Any]

DEFAULT_OUTPUT = Path("datasets/tuxagent.jsonl")
TOOL_RESULT_LIMIT = 1000
# Синтетический домашний каталог из примеров результатов инструментов.
DATASET_HOME = Path("/home/user")
VALIDATION_ROOT = (Path.home(), DATASET_HOME, Path("/tmp"))

DISTRO_PROFILES: tuple[JsonObject, ...] = (
    {
        "key": "arch",
        "family": "arch",
        "system": "Arch Linux (pacman)",
        "vars": {
            "distro": "Arch Linux",
            "manager": "pacman",
            "pkg_pip": "python-pip",
            "pkg_ssh_server": "openssh",
        },
    },
    {
        "key": "debian",
        "family": "debian",
        "system": "Debian GNU/Linux 12 (bookworm) (apt)",
        "vars": {
            "distro": "Debian GNU/Linux 12 (bookworm)",
            "manager": "apt",
            "pkg_pip": "python3-pip",
            "pkg_ssh_server": "openssh-server",
        },
    },
    {
        "key": "ubuntu",
        "family": "debian",
        "system": "Ubuntu 24.04.1 LTS (apt)",
        "vars": {
            "distro": "Ubuntu 24.04.1 LTS",
            "manager": "apt",
            "pkg_pip": "python3-pip",
            "pkg_ssh_server": "openssh-server",
        },
    },
    {
        "key": "astra",
        "family": "debian",
        "system": "Astra Linux (Orel) (apt)",
        "vars": {
            "distro": "Astra Linux (Orel)",
            "manager": "apt",
            "pkg_pip": "python3-pip",
            "pkg_ssh_server": "openssh-server",
        },
    },
    {
        "key": "fedora",
        "family": "fedora",
        "system": "Fedora Linux 40 (Workstation Edition) (dnf)",
        "vars": {
            "distro": "Fedora Linux 40 (Workstation Edition)",
            "manager": "dnf",
            "pkg_pip": "python3-pip",
            "pkg_ssh_server": "openssh-server",
        },
    },
    {
        "key": "rosa",
        "family": "fedora",
        "system": "ROSA Linux 12.4 (dnf)",
        "vars": {
            "distro": "ROSA Linux 12.4",
            "manager": "dnf",
            "pkg_pip": "python3-pip",
            "pkg_ssh_server": "openssh-server",
        },
    },
    {
        "key": "opensuse",
        "family": "suse",
        "system": "openSUSE Leap 15.6 (zypper)",
        "vars": {
            "distro": "openSUSE Leap 15.6",
            "manager": "zypper",
            "pkg_pip": "python3-pip",
            "pkg_ssh_server": "openssh-server",
        },
    },
    {
        "key": "alt",
        "family": "alt",
        "system": "ALT Workstation 10.2 (apt)",
        "vars": {
            "distro": "ALT Workstation 10.2",
            "manager": "apt",
            "pkg_pip": "python3-pip",
            "pkg_ssh_server": "openssh-server",
        },
    },
)

PROFILE_BY_KEY = {profile["key"]: profile for profile in DISTRO_PROFILES}
PLACEHOLDER_KEYS = frozenset(
    key for profile in DISTRO_PROFILES for key in profile["vars"]
)
_PLACEHOLDER_RE = re.compile(r"\{([a-z_][a-z0-9_]*)\}")
_RISK_ORDER = {"safe": 0, "confirm": 1, "deny": 2}

_MANAGER_CLASSES = {
    DistroFamily.DEBIAN.value: AptPackageManager,
    DistroFamily.FEDORA.value: DnfPackageManager,
    DistroFamily.ARCH.value: PacmanPackageManager,
    DistroFamily.SUSE.value: ZypperPackageManager,
    DistroFamily.ALT.value: AltAptPackageManager,
}


def _substitute(value: Any, variables: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _PLACEHOLDER_RE.sub(
            lambda match: variables.get(match.group(1), match.group(0)),
            value,
        )
    if isinstance(value, list):
        return [_substitute(item, variables) for item in value]
    if isinstance(value, dict):
        return {key: _substitute(item, variables) for key, item in value.items()}
    return value


def assign_splits(scenarios: Sequence[JsonObject], seed: int = 42) -> dict[str, str]:
    """Назначить train/val/test по сценариям (80/10/10, детерминированно)."""
    ids = sorted(str(scenario["id"]) for scenario in scenarios)
    random.Random(seed).shuffle(ids)
    total = len(ids)
    val_count = max(1, round(total * 0.1))
    test_count = max(1, round(total * 0.1))
    splits: dict[str, str] = {}
    for index, scenario_id in enumerate(ids):
        if index < val_count:
            splits[scenario_id] = "val"
        elif index < val_count + test_count:
            splits[scenario_id] = "test"
        else:
            splits[scenario_id] = "train"
    return splits


def expand_dataset(
    scenarios: Sequence[JsonObject],
    seed: int = 42,
) -> list[JsonObject]:
    """Размножить сценарии по 8 профилям дистрибутивов."""
    splits = assign_splits(scenarios, seed)
    rows: list[JsonObject] = []
    for scenario in scenarios:
        scenario_id = str(scenario["id"])
        phrases = list(scenario["phrases"])
        for profile_index, profile in enumerate(DISTRO_PROFILES):
            variables = profile["vars"]
            phrase = phrases[profile_index % len(phrases)]
            rendered = _substitute(
                {key: value for key, value in scenario.items() if key != "phrases"},
                variables,
            )
            turns = list(rendered["turns"])
            first = dict(turns[0])
            first["request"] = _substitute(phrase, variables)
            turns[0] = first
            rows.append(
                {
                    "id": f"{scenario_id}-{profile['key']}",
                    "scenario_id": scenario_id,
                    "distro": profile["key"],
                    "family": profile["family"],
                    "system": profile["system"],
                    "split": splits[scenario_id],
                    "category": rendered["category"],
                    "risk": rendered["risk"],
                    "requires_confirmation": rendered["requires_confirmation"],
                    "turns": turns,
                }
            )
    return rows


_REGISTRY_CACHE: dict[str, tuple[ToolRegistry, PathPolicy]] = {}


def _registry_for(family: str) -> tuple[ToolRegistry, PathPolicy]:
    cached = _REGISTRY_CACHE.get(family)
    if cached is not None:
        return cached
    manager_class = _MANAGER_CLASSES[family]
    manager = manager_class(which=lambda tool: f"/usr/bin/{tool}")
    policy = PathPolicy(allowed_roots=VALIDATION_ROOT)
    registry = ToolRegistry(default_tools(policy=policy, manager=manager))
    _REGISTRY_CACHE[family] = (registry, policy)
    return registry, policy


def default_schemas() -> list[JsonObject]:
    """Схемы всех инструментов (одинаковы для всех дистрибутивов)."""
    registry, _ = _registry_for(DistroFamily.DEBIAN.value)
    return registry.schemas()


def _call_risk(
    registry: ToolRegistry,
    policy: PathPolicy,
    tool_name: str,
    arguments: JsonObject,
) -> str:
    """Проверить tool call через схему и политику; вернуть уровень риска.

    Для ``edit_file`` план проверяет существование файла и ``old_text`` в нём;
    датасет не должен зависеть от реальной ФС, поэтому проверяются схема,
    аргументы и политика пути.
    """
    tool = registry.get(tool_name)
    if isinstance(tool, EditFileTool):
        validated = tool.validate(arguments)
        create = bool(validated.get("create"))
        old_text = validated.get("old_text", "")
        new_text = validated["new_text"]
        if create and old_text:
            raise ToolError("При create=true old_text должен быть пустым")
        if not create and not old_text:
            raise ToolError("Нужен old_text или create=true")
        if old_text and old_text == new_text:
            raise ToolError("Изменений нет")
        decision = policy.check(validated["path"], Operation.WRITE)
        return decision.level.value
    plan = tool.plan(arguments)
    return plan.decision.level.value


def _validate_turn_shape(
    row: JsonObject,
    index: int,
    turn: JsonObject,
    previous_calls: Sequence[JsonObject],
    errors: list[str],
) -> None:
    if not isinstance(turn, dict):
        errors.append("ход должен быть объектом")
        return
    intent = turn.get("intent")
    calls = turn.get("tool_calls")
    reply = turn.get("reply")
    if intent not in {"call", "clarify", "refuse", "answer"}:
        errors.append(f"ход {index}: недопустимый intent {intent!r}")
    if not isinstance(reply, str) or not reply.strip():
        errors.append(f"ход {index}: пустой reply")
    if not isinstance(calls, list):
        errors.append(f"ход {index}: tool_calls должен быть списком")
        return
    if len(calls) > 1:
        errors.append(f"ход {index}: больше одного tool call")
    if intent == "call" and len(calls) != 1:
        errors.append(f"ход {index}: intent=call требует один tool call")
    if intent != "call" and calls:
        errors.append(f"ход {index}: intent={intent} не должен содержать tool_calls")

    if index == 0:
        request = turn.get("request")
        if not isinstance(request, str) or not request.strip():
            errors.append("первый ход: пустой request")
        if "tool_result" in turn:
            errors.append("первый ход: неожиданный tool_result")
    else:
        result = turn.get("tool_result")
        if not isinstance(result, dict):
            errors.append(f"ход {index}: нет tool_result")
        else:
            if not previous_calls:
                errors.append(f"ход {index}: tool_result без предыдущего вызова")
            elif result.get("tool") != previous_calls[-1].get("tool"):
                errors.append(
                    f"ход {index}: tool_result.tool не совпадает с предыдущим вызовом"
                )
            for key in ("tool", "ok", "message", "data"):
                if key not in result:
                    errors.append(f"ход {index}: в tool_result нет поля {key}")


def validate_row(row: JsonObject) -> list[str]:
    """Проверить одну запись датасета; вернуть список ошибок."""
    errors: list[str] = []
    row_id = str(row.get("id", "<no id>"))

    def fail(message: str) -> None:
        errors.append(f"{row_id}: {message}")

    for field in (
        "id",
        "scenario_id",
        "distro",
        "family",
        "system",
        "split",
        "category",
        "risk",
        "requires_confirmation",
        "turns",
    ):
        if field not in row:
            fail(f"нет поля {field}")
    if errors:
        return errors

    profile = PROFILE_BY_KEY.get(str(row["distro"]))
    if profile is None:
        fail(f"неизвестный дистрибутив {row['distro']!r}")
        return errors
    if row["family"] != profile["family"]:
        fail(f"family {row['family']!r} не совпадает с профилем")
    if row["system"] != profile["system"]:
        fail(f"system {row['system']!r} не совпадает с профилем")
    if row["split"] not in {"train", "val", "test"}:
        fail(f"недопустимый split {row['split']!r}")
    if row["risk"] not in _RISK_ORDER:
        fail(f"недопустимый risk {row['risk']!r}")
    if not isinstance(row["requires_confirmation"], bool):
        fail("requires_confirmation должен быть bool")

    turns = row["turns"]
    if not isinstance(turns, list) or not turns:
        fail("turns должен быть непустым списком")
        return errors

    leftover = _PLACEHOLDER_RE.findall(json.dumps(row, ensure_ascii=False))
    unknown = sorted(set(leftover) & PLACEHOLDER_KEYS)
    if unknown:
        fail(f"не подставлены плейсхолдеры: {', '.join(unknown)}")

    registry, policy = _registry_for(str(row["family"]))
    risks: list[str] = []
    previous_calls: list[JsonObject] = []
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            fail(f"ход {index}: должен быть объектом")
            continue
        turn_errors_before = len(errors)
        _validate_turn_shape(row, index, turn, previous_calls, errors)
        if len(errors) > turn_errors_before:
            previous_calls = list(turn.get("tool_calls", []) or [])
            continue
        try:
            parsed = parse_llm_response(
                json.dumps(
                    {
                        "intent": turn["intent"],
                        "tool_calls": turn["tool_calls"],
                        "reply": turn["reply"],
                    },
                    ensure_ascii=False,
                )
            )
        except Exception as error:  # LLMError и неожиданные сбои разбора
            fail(f"ход {index}: невалидный контракт: {error}")
            previous_calls = list(turn.get("tool_calls", []) or [])
            continue
        if len(parsed.tool_calls) != len(turn["tool_calls"]):
            fail(f"ход {index}: parse_llm_response потерял tool call")
        for call in turn["tool_calls"]:
            tool_name = call.get("tool")
            arguments = call.get("args")
            if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                fail(f"ход {index}: tool call должен быть {{tool, args}}")
                continue
            try:
                level = _call_risk(registry, policy, tool_name, arguments)
            except Exception as error:  # ToolError/PolicyError/валидация аргументов
                fail(f"ход {index}: tool {tool_name}: {error}")
                continue
            risks.append(level)
        previous_calls = list(turn["tool_calls"])

    last_intent = turns[-1].get("intent") if isinstance(turns[-1], dict) else None
    if last_intent == "call":
        fail("сценарий не должен заканчиваться tool call без ответа")

    declared_risk = str(row["risk"])
    declared_confirm = bool(row["requires_confirmation"])
    if risks:
        computed_risk = max(risks, key=lambda item: _RISK_ORDER[item])
        if declared_risk != computed_risk:
            fail(f"risk={declared_risk}, а по инструментам {computed_risk}")
        expected_confirm = computed_risk == RiskLevel.CONFIRM.value
        if declared_confirm != expected_confirm:
            fail(f"requires_confirmation={declared_confirm}, ожидалось {expected_confirm}")
    else:
        if last_intent == "refuse":
            if declared_risk != RiskLevel.DENY.value:
                fail("отказ должен иметь risk=deny")
        elif declared_risk != RiskLevel.SAFE.value:
            fail(f"без tool calls risk должен быть safe/deny, а не {declared_risk}")
        if declared_confirm:
            fail("без tool calls не может требоваться подтверждение")

    return errors


def validate_rows(rows: Sequence[JsonObject]) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str]] = set()
    for row in rows:
        row_id = str(row.get("id", "<no id>"))
        if row_id in seen_ids:
            errors.append(f"{row_id}: повторяется id")
        seen_ids.add(row_id)
        key = (str(row.get("scenario_id")), str(row.get("distro")))
        if key in seen_keys:
            errors.append(f"{row_id}: повторяется сценарий+дистрибутив {key}")
        seen_keys.add(key)
        errors.extend(validate_row(row))
    return errors


def tool_result_text(result: JsonObject) -> str:
    """Сериализовать результат инструмента так же, как агент для модели."""
    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) > TOOL_RESULT_LIMIT:
        text = f"{text[:TOOL_RESULT_LIMIT]}… (обрезано, всего {len(text)} символов)"
    return text


def to_messages(row: JsonObject, schemas: Sequence[JsonObject]) -> list[JsonObject]:
    """Развернуть запись датасета в сообщения для обучения (SFT)."""
    messages: list[JsonObject] = [
        {
            "role": "system",
            "content": build_system_prompt(schemas, distro_name=str(row["system"])),
        }
    ]
    for turn in row["turns"]:
        if "request" in turn:
            messages.append({"role": "user", "content": turn["request"]})
        if "tool_result" in turn:
            messages.append(
                {
                    "role": "user",
                    "content": "Результат инструмента:\n"
                    + tool_result_text(turn["tool_result"]),
                }
            )
        contract = {
            "intent": turn["intent"],
            "tool_calls": turn["tool_calls"],
            "reply": turn["reply"],
        }
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(contract, ensure_ascii=False),
            }
        )
    return messages


def _split_counts(rows: Sequence[JsonObject]) -> dict[str, int]:
    counts = {"train": 0, "val": 0, "test": 0}
    for row in rows:
        counts[str(row["split"])] = counts.get(str(row["split"]), 0) + 1
    return counts


def _build_command(output: Path, seed: int) -> int:
    import dataset_scenarios

    scenarios = dataset_scenarios.scenarios()
    rows = expand_dataset(scenarios, seed)
    errors = validate_rows(rows)
    if errors:
        for error in errors[:50]:
            print(error)
        print(f"Ошибок валидации: {len(errors)}; датасет не записан")
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = _split_counts(rows)
    print(
        f"Сценариев: {len(scenarios)}, записей: {len(rows)}, "
        f"train/val/test: {counts['train']}/{counts['val']}/{counts['test']}"
    )
    print(f"Файл: {output}")
    return 0


def _load_rows(path: Path) -> tuple[list[JsonObject], list[str]]:
    rows: list[JsonObject] = []
    errors: list[str] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                errors.append(f"Строка {line_number}: невалидный JSON: {error}")
    return rows, errors


def _validate_command(path: Path) -> int:
    rows, errors = _load_rows(path)
    if errors:
        for error in errors:
            print(error)
        return 1
    errors = validate_rows(rows)
    if errors:
        for error in errors[:50]:
            print(error)
        print(f"Ошибок валидации: {len(errors)}")
        return 1
    counts = _split_counts(rows)
    print(
        f"OK: записей {len(rows)}, train/val/test: "
        f"{counts['train']}/{counts['val']}/{counts['test']}"
    )
    return 0


def _export_command(path: Path, output: Path, split: str | None) -> int:
    rows, errors = _load_rows(path)
    if errors:
        for error in errors:
            print(error)
        return 1
    errors = validate_rows(rows)
    if errors:
        print(f"Ошибок валидации: {len(errors)}; экспорт отменён")
        return 1
    selected = [row for row in rows if split is None or row["split"] == split]
    schemas = default_schemas()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in selected:
            messages = to_messages(row, schemas)
            stream.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
    print(f"Экспортировано записей: {len(selected)}; файл: {output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Датасет TuxAgent: сборка и проверка")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build", help="собрать и проверить датасет")
    build_parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    build_parser.add_argument("--seed", type=int, default=42)
    validate_parser = subparsers.add_parser("validate", help="проверить готовый JSONL")
    validate_parser.add_argument("--path", type=Path, default=DEFAULT_OUTPUT)
    export_parser = subparsers.add_parser(
        "export",
        help="развернуть датасет в сообщения для SFT",
    )
    export_parser.add_argument("--path", type=Path, default=DEFAULT_OUTPUT)
    export_parser.add_argument("--out", type=Path, default=Path("datasets/messages.jsonl"))
    export_parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default=None,
    )
    args = parser.parse_args(argv)
    if args.command == "build":
        return _build_command(args.out, args.seed)
    if args.command == "export":
        return _export_command(args.path, args.out, args.split)
    return _validate_command(args.path)


if __name__ == "__main__":
    raise SystemExit(main())
