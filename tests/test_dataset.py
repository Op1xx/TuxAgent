"""Датасет: генератор, валидатор, разбиение и конвертация в сообщения."""

from __future__ import annotations

import json
from pathlib import Path

import dataset
import dataset_scenarios
from llm import parse_llm_response

EXPECTED_TOOLS = {
    "find_files",
    "list_dir",
    "read_info",
    "read_file",
    "mkdir",
    "edit_file",
    "move_to_trash",
    "delete",
    "package_search",
    "package_is_installed",
    "package_install",
    "package_remove",
    "package_update_index",
    "package_clean_cache",
}


def _built() -> list[dict]:
    return dataset.expand_dataset(dataset_scenarios.scenarios(), seed=42)


def test_dataset_is_large_and_valid() -> None:
    scenarios = dataset_scenarios.scenarios()
    rows = _built()

    assert len(scenarios) >= 200
    assert len(rows) == len(scenarios) * len(dataset.DISTRO_PROFILES)
    assert 1000 <= len(rows) <= 3000
    assert dataset.validate_rows(rows) == []

    distros = {row["distro"] for row in rows}
    assert distros == set(dataset.PROFILE_BY_KEY)
    counts = {name: sum(1 for row in rows if row["distro"] == name) for name in distros}
    assert len(set(counts.values())) == 1

    tools = {
        call["tool"]
        for row in rows
        for turn in row["turns"]
        for call in turn["tool_calls"]
    }
    assert tools == EXPECTED_TOOLS

    intents = {turn["intent"] for row in rows for turn in row["turns"]}
    assert intents == {"call", "clarify", "refuse", "answer"}

    risks = {row["risk"] for row in rows}
    assert risks == {"safe", "confirm", "deny"}


def test_split_by_scenario_and_sizes() -> None:
    rows = _built()
    splits_by_scenario: dict[str, set[str]] = {}
    for row in rows:
        splits_by_scenario.setdefault(row["scenario_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in splits_by_scenario.values())

    counts = {
        split: sum(1 for row in rows if row["split"] == split)
        for split in ("train", "val", "test")
    }
    assert counts["train"] > counts["val"] > 0
    assert counts["test"] > 0
    assert abs(counts["val"] - counts["test"]) <= len(dataset.DISTRO_PROFILES)


def test_distro_specific_packages_and_prompt() -> None:
    rows = {row["id"]: row for row in _built()}
    arch = rows["install-pip-via-search-arch"]
    debian = rows["install-pip-via-search-debian"]
    arch_call = arch["turns"][1]
    debian_call = debian["turns"][1]
    assert arch_call["tool_calls"][0]["args"] == {"packages": ["python-pip"]}
    assert debian_call["tool_calls"][0]["args"] == {"packages": ["python3-pip"]}
    assert arch_call["tool_result"]["data"]["items"][0]["name"] == "python-pip"

    schemas = dataset.default_schemas()
    arch_messages = dataset.to_messages(arch, schemas)
    debian_messages = dataset.to_messages(debian, schemas)
    assert "Arch Linux (pacman)" in arch_messages[0]["content"]
    assert "Debian GNU/Linux 12 (bookworm) (apt)" in debian_messages[0]["content"]
    assert "python-pip" in arch_messages[0]["content"] or "pacman" in arch_messages[0]["content"]


def test_opencode_config_chain_messages() -> None:
    rows = _built()
    row = next(
        item
        for item in rows
        if item["scenario_id"] == "chain-opencode-config" and item["distro"] == "arch"
    )
    assert row["turns"][0]["request"] in {
        "найди и выведи мне конфиг опенкода",
        "найди конфиг opencode и покажи его содержимое",
        "покажи конфиг опенкода",
        "где лежит конфиг opencode? выведи его",
    }
    first_call = row["turns"][0]["tool_calls"][0]
    assert first_call["tool"] == "find_files"
    assert first_call["args"] == {"path": "~/.config", "pattern": "*opencode*"}
    found_path = row["turns"][1]["tool_result"]["data"]["items"][0]["path"]
    assert row["turns"][1]["tool_calls"][0]["args"]["path"] == found_path
    assert row["turns"][-1]["intent"] == "answer"

    messages = dataset.to_messages(row, dataset.default_schemas())
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert messages[1]["content"] == row["turns"][0]["request"]
    assert messages[3]["content"].startswith("Результат инструмента:\n")
    for message in messages:
        if message["role"] != "assistant":
            continue
        parsed = parse_llm_response(message["content"])
        assert parsed.content
        if parsed.tool_calls:
            assert message["content"].find('"tool_calls"') != -1


def test_validator_catches_broken_rows() -> None:
    row = _built()[0]
    broken = json.loads(json.dumps(row))
    broken["turns"][0]["tool_calls"][0]["tool"] = "unknown_tool"
    assert any("неизвестный инструмент" in error.lower() or "tool" in error.lower()
               for error in dataset.validate_row(broken))

    wrong_risk = json.loads(json.dumps(row))
    wrong_risk["risk"] = "confirm"
    errors = dataset.validate_row(wrong_risk)
    assert any("risk=" in error for error in errors)

    missing = json.loads(json.dumps(row))
    missing["turns"][0]["request"] = "поставь {pkg_pip}"
    assert any("плейсхолдер" in error for error in dataset.validate_row(missing))


def test_committed_dataset_valid() -> None:
    path = Path("datasets/tuxagent.jsonl")
    assert path.exists()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) >= 1000
    assert dataset.validate_rows(rows) == []
