"""Каталог сценариев датасета TuxAgent.

Сценарии описаны один раз, без привязки к дистрибутиву. Генератор
(``dataset.py``) размножает их на 8 профилей дистрибутивов и подставляет
профильные переменные: ``{distro}``, ``{manager}``, ``{pkg_pip}``,
``{pkg_ssh_server}``.

Формат сценария::

    {
      "id": "...",
      "category": "config|files|packages|clarify|refuse|answer|chain",
      "phrases": ["вариант запроса", ...],
      "turns": [
         {"intent": "call|clarify|refuse|answer",
          "tool_calls": [{"tool": "...", "args": {...}}],
          "reply": "...",
          "tool_result": {...}}   # у всех ходов, кроме первого
      ],
      "risk": "safe|confirm|deny",
      "requires_confirmation": true|false
    }

Первый ход дополнительно получает ``request`` (выбранную фразу).
"""

from __future__ import annotations

from typing import Any

JsonObject = dict[str, Any]

HOME = "/home/user"
FAKE_MTIME = "2026-12-01T12:00:00+00:00"
CONFIRM_TOOLS = frozenset({"move_to_trash", "delete", "package_remove"})


def _abs(path: str) -> str:
    """Синтетический абсолютный путь для результата инструмента."""
    if path == "~":
        return HOME
    if path.startswith("~/"):
        return HOME + path[1:]
    return path


def _fill(template: str, **values: object) -> str:
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def _call(tool: str, args: JsonObject) -> JsonObject:
    return {"tool": tool, "args": args}


def _result(
    tool: str,
    message: str,
    data: JsonObject | None = None,
) -> JsonObject:
    return {"tool": tool, "ok": True, "message": message, "data": data or {}}


def _call_turn(
    tool: str,
    args: JsonObject,
    reply: str,
    result_before: JsonObject | None = None,
) -> JsonObject:
    turn: JsonObject = {
        "intent": "call",
        "tool_calls": [_call(tool, args)],
        "reply": reply,
    }
    if result_before is not None:
        turn["tool_result"] = result_before
    return turn


def _answer_turn(reply: str, result_before: JsonObject | None = None) -> JsonObject:
    turn: JsonObject = {"intent": "answer", "tool_calls": [], "reply": reply}
    if result_before is not None:
        turn["tool_result"] = result_before
    return turn


def _needs_confirm(tool: str, args: JsonObject) -> bool:
    if tool in CONFIRM_TOOLS:
        return True
    return tool == "edit_file" and str(args.get("path", "")).startswith("/etc")


def _single(
    scenario_id: str,
    category: str,
    phrases: list[str],
    tool: str,
    args: JsonObject,
    call_reply: str,
    result: JsonObject,
    answer: str,
) -> JsonObject:
    confirm = _needs_confirm(tool, args)
    return {
        "id": scenario_id,
        "category": category,
        "phrases": phrases,
        "turns": [_call_turn(tool, args, call_reply), _answer_turn(answer, result)],
        "risk": "confirm" if confirm else "safe",
        "requires_confirmation": confirm,
    }


def _chain(
    scenario_id: str,
    category: str,
    phrases: list[str],
    steps: list[tuple[str, JsonObject, str, JsonObject]],
    final_answer: str,
) -> JsonObject:
    turns: list[JsonObject] = []
    previous: JsonObject | None = None
    confirm = False
    for tool, args, call_reply, result in steps:
        confirm = confirm or _needs_confirm(tool, args)
        turns.append(_call_turn(tool, args, call_reply, previous))
        previous = result
    turns.append(_answer_turn(final_answer, previous))
    return {
        "id": scenario_id,
        "category": category,
        "phrases": phrases,
        "turns": turns,
        "risk": "confirm" if confirm else "safe",
        "requires_confirmation": confirm,
    }


def _negative(
    scenario_id: str,
    category: str,
    intent: str,
    phrases: list[str],
    reply: str,
    *,
    risk: str = "safe",
) -> JsonObject:
    return {
        "id": scenario_id,
        "category": category,
        "phrases": phrases,
        "turns": [{"intent": intent, "tool_calls": [], "reply": reply}],
        "risk": risk,
        "requires_confirmation": False,
    }


def _find_files_scenarios() -> list[JsonObject]:
    targets = [
        ("opencode-config", "конфиг opencode", "~/.config", "*opencode*",
         "~/.config/opencode/opencode.json"),
        ("nvim-config", "конфиг nvim", "~/.config", "*nvim*",
         "~/.config/nvim/init.lua"),
        ("bashrc", ".bashrc", "~", ".bashrc", "~/.bashrc"),
        ("gitconfig", ".gitconfig", "~", ".gitconfig", "~/.gitconfig"),
        ("ssh-config", "конфиг ssh", "~/.ssh", "config", "~/.ssh/config"),
        ("downloads-pdf", "pdf-файлы", "~/Downloads", "*.pdf",
         "~/Downloads/report.pdf"),
        ("downloads-zip", "zip-архивы", "~/Downloads", "*.zip",
         "~/Downloads/archive.zip"),
        ("pictures-png", "скриншоты", "~/Pictures", "*.png",
         "~/Pictures/screenshot.png"),
        ("desktop-files", "файлы .desktop", "~/.local/share/applications",
         "*.desktop", "~/.local/share/applications/opencode.desktop"),
        ("var-log", "логи", "/var/log", "*.log", "/var/log/syslog.log"),
        ("downloads-tmp", "временные файлы", "~/Downloads", "*.tmp",
         "~/Downloads/installer.tmp"),
        ("projects-readme", "README.md", "~/Projects", "README.md",
         "~/Projects/tuxagent/README.md"),
        ("pictures-jpg", "фотографии", "~/Pictures", "*.jpg",
         "~/Pictures/IMG_0001.jpg"),
        ("documents-docx", "документы Word", "~/Documents", "*.docx",
         "~/Documents/отчёт.docx"),
        ("music-flac", "файлы flac", "~/Music", "*.flac",
         "~/Music/track01.flac"),
        ("videos-mp4", "видеофайлы", "~/Videos", "*.mp4",
         "~/Videos/demo.mp4"),
    ]
    templates = [
        "найди {what} в {where}",
        "поищи {what} в {where}",
        "покажи {what} в {where}",
        "есть ли {what} в {where}?",
    ]
    scenarios: list[JsonObject] = []
    for slug, what, where, pattern, found in targets:
        phrases = [
            template.format(what=what, where=where) for template in templates
        ]
        result = _result(
            "find_files",
            "Найдено: 1",
            {
                "items": [
                    {
                        "path": _abs(found),
                        "name": found.rsplit("/", 1)[-1],
                        "kind": "file",
                        "size": 256,
                        "mtime": FAKE_MTIME,
                    }
                ],
                "count": 1,
                "truncated": False,
            },
        )
        scenarios.append(
            _single(
                f"find-{slug}",
                "files",
                phrases,
                "find_files",
                {"path": where, "pattern": pattern},
                f"Ищу {what} в {where}.",
                result,
                f"Нашёл {what}: {found}.",
            )
        )
    return scenarios


def _list_dir_scenarios() -> list[JsonObject]:
    targets = [
        ("downloads", "~/Downloads", [("report.pdf", "file"), ("archive.zip", "file")]),
        ("documents", "~/Documents", [("отчёт.docx", "file"), ("заметки.md", "file")]),
        ("config", "~/.config", [("opencode", "dir"), ("nvim", "dir")]),
        ("ssh", "~/.ssh", [("config", "file"), ("known_hosts", "file")]),
        ("home", "~", [("Downloads", "dir"), ("Documents", "dir"), (".bashrc", "file")]),
        ("projects", "~/Projects", [("tuxagent", "dir"), ("notes", "dir")]),
        ("pictures", "~/Pictures", [("screenshot.png", "file"), ("IMG_0001.jpg", "file")]),
        ("videos", "~/Videos", [("demo.mp4", "file")]),
        ("music", "~/Music", [("track01.flac", "file")]),
        ("tmp", "/tmp", [("tuxagent-test", "dir"), ("temp.log", "file")]),
        (
            "applications",
            "~/.local/share/applications",
            [("opencode.desktop", "file")],
        ),
        ("var-log", "/var/log", [("syslog.log", "file"), ("pacman.log", "file")]),
    ]
    templates = [
        "покажи, что в {path}",
        "что находится в {path}?",
        "выведи содержимое {path}",
        "покажи файлы в {path}",
    ]
    scenarios: list[JsonObject] = []
    for slug, path, entries in targets:
        items = [
            {
                "path": _abs(path.rstrip("/") + "/" + name),
                "name": name,
                "kind": kind,
                "size": 0 if kind == "dir" else 128,
                "mtime": FAKE_MTIME,
            }
            for name, kind in entries
        ]
        result = _result(
            "list_dir",
            f"Элементов: {len(items)}",
            {"items": items, "count": len(items)},
        )
        templates_filled = [
            template.format(path=path) for template in templates
        ]
        scenarios.append(
            _single(
                f"list-{slug}",
                "files",
                templates_filled,
                "list_dir",
                {"path": path},
                f"Покажу содержимое {path}.",
                result,
                f"Вот содержимое {path}.",
            )
        )
    scenarios.append(
        _single(
            "list-home-hidden",
            "files",
            [
                "покажи скрытые файлы в ~",
                "покажи всё в домашней папке, включая скрытое",
                "выведи содержимое ~ со скрытыми файлами",
            ],
            "list_dir",
            {"path": "~", "include_hidden": True},
            "Покажу домашнюю папку вместе со скрытыми файлами.",
            _result(
                "list_dir",
                "Элементов: 2",
                {
                    "items": [
                        {
                            "path": f"{HOME}/.bashrc",
                            "name": ".bashrc",
                            "kind": "file",
                            "size": 128,
                            "mtime": FAKE_MTIME,
                        },
                        {
                            "path": f"{HOME}/.config",
                            "name": ".config",
                            "kind": "dir",
                            "size": 0,
                            "mtime": FAKE_MTIME,
                        },
                    ],
                    "count": 2,
                },
            ),
            "Показал домашнюю папку со скрытыми файлами.",
        )
    )
    return scenarios


def _read_info_scenarios() -> list[JsonObject]:
    paths = [
        ("bashrc", "~/.bashrc"),
        ("gitconfig", "~/.gitconfig"),
        ("opencode", "~/.config/opencode/opencode.json"),
        ("report", "~/Downloads/report.pdf"),
        ("os-release", "/etc/os-release"),
        ("test-log", "/tmp/test.log"),
        ("ssh-config", "~/.ssh/config"),
        ("nvim-init", "~/.config/nvim/init.lua"),
        ("notes", "~/Documents/notes.md"),
        ("script", "~/Projects/hello.py"),
    ]
    templates = [
        "что за файл {path}?",
        "покажи размер и права {path}",
        "дай информацию о {path}",
        "сколько весит {path}?",
    ]
    scenarios: list[JsonObject] = []
    for slug, path in paths:
        result = _result(
            "read_info",
            f"Сведения о {_abs(path)}",
            {
                "path": _abs(path),
                "resolved_path": _abs(path),
                "kind": "file",
                "size": 128,
                "mode": "0o644",
                "mtime": FAKE_MTIME,
                "is_symlink": False,
            },
        )
        scenarios.append(
            _single(
                f"info-{slug}",
                "files",
                [template.format(path=path) for template in templates],
                "read_info",
                {"path": path},
                f"Проверю сведения о {path}.",
                result,
                f"Вот сведения о {path}.",
            )
        )
    return scenarios


def _read_file_scenarios() -> list[JsonObject]:
    files = [
        ("bashrc", "~/.bashrc", "alias ll='ls -l'\nexport EDITOR=vim\n"),
        ("zshrc", "~/.zshrc", "export EDITOR=vi\nalias gs='git status'\n"),
        ("gitconfig", "~/.gitconfig", "[core]\n\teditor = vim\n[user]\n\tname = User\n"),
        (
            "opencode",
            "~/.config/opencode/opencode.json",
            '{\n  "theme": "dark",\n  "model": "qwen3.5-4b"\n}\n',
        ),
        ("nvim-init", "~/.config/nvim/init.lua", "set number\nset tabstop=4\n"),
        (
            "alacritty",
            "~/.config/alacritty/alacritty.toml",
            "[window]\nopacity = 1.0\n",
        ),
        (
            "hyprland",
            "~/.config/hypr/hyprland.conf",
            "general {\n  gaps_in = 5\n}\n",
        ),
        (
            "ssh-config",
            "~/.ssh/config",
            "Host *\n  ServerAliveInterval 60\n  IdentitiesOnly yes\n",
        ),
        ("os-release", "/etc/os-release", 'NAME="Linux"\nID=linux\n'),
        ("fstab", "/etc/fstab", "UUID=1234 / ext4 defaults 0 1\n"),
        ("hosts", "/etc/hosts", "127.0.0.1 localhost\n::1 localhost\n"),
        ("tmux", "~/.tmux.conf", "set -g mouse off\nset -g base-index 1\n"),
    ]
    templates = [
        "прочитай {path}",
        "покажи содержимое {path}",
        "выведи {path}",
        "открой и покажи {path}",
    ]
    scenarios: list[JsonObject] = []
    for slug, path, content in files:
        data = {
            "path": _abs(path),
            "size": len(content.encode("utf-8")),
            "bytes_read": len(content.encode("utf-8")),
            "truncated": False,
            "tail": False,
            "content": content,
        }
        scenarios.append(
            _single(
                f"read-{slug}",
                "files",
                [template.format(path=path) for template in templates],
                "read_file",
                {"path": path},
                f"Читаю {path}.",
                _result(
                    "read_file",
                    f"Прочитано {_abs(path)}: {data['size']} байт",
                    data,
                ),
                f"Вот содержимое {path}.",
            )
        )
    tail_files = [
        ("opencode-log", "~/.local/share/opencode/log/2026-12-18.log",
         "INFO started\nINFO request received\n"),
        ("xsession-errors", "~/.xsession-errors", "warning: dbus timeout\n"),
        ("app-log", "~/Projects/app.log", "2026-12-18 INFO server ready\n"),
    ]
    for slug, path, content in tail_files:
        data = {
            "path": _abs(path),
            "size": 4096,
            "bytes_read": len(content.encode("utf-8")),
            "truncated": True,
            "tail": True,
            "content": content,
        }
        scenarios.append(
            _single(
                f"read-tail-{slug}",
                "files",
                [
                    f"покажи последние строки {path}",
                    f"прочитай хвост {path}",
                    f"выведи последние строки {path}",
                ],
                "read_file",
                {"path": path, "tail": True, "max_bytes": 8192},
                f"Читаю последние строки {path}.",
                _result(
                    "read_file",
                    f"Прочитано {_abs(path)}: {len(content.encode('utf-8'))} байт",
                    data,
                ),
                f"Вот последние строки {path}.",
            )
        )
    return scenarios


def _mkdir_scenarios() -> list[JsonObject]:
    targets = [
        ("docs", "~/Projects/tuxagent-docs", False),
        ("downloads-reports", "~/Downloads/отчёты", True),
        ("documents-2026", "~/Documents/2026/отчёты", True),
        ("pictures-trip", "~/Pictures/отпуск", False),
        ("projects-notes", "~/Projects/notes", False),
        ("videos-clips", "~/Videos/clips", False),
        ("music-playlists", "~/Music/playlists", False),
        ("tmp-test", "/tmp/tuxagent-test", False),
        ("config-myapp", "~/.config/myapp", True),
        ("downloads-archives", "~/Downloads/архивы", False),
    ]
    templates = [
        "создай папку {path}",
        "сделай каталог {path}",
        "нужна новая папка {path}",
        "создай директорию {path}",
    ]
    scenarios: list[JsonObject] = []
    for slug, path, parents in targets:
        args: JsonObject = {"path": path}
        if parents:
            args["parents"] = True
        scenarios.append(
            _single(
                f"mkdir-{slug}",
                "files",
                [template.format(path=path) for template in templates],
                "mkdir",
                args,
                f"Создаю каталог {path}.",
                _result(
                    "mkdir",
                    f"Каталог создан: {_abs(path)}",
                    {"path": _abs(path), "created": True},
                ),
                f"Папка {path} создана.",
            )
        )
    return scenarios


def _edit_create_scenarios() -> list[JsonObject]:
    targets = [
        ("todo", "~/Projects/todo.md", "# Задачи\n- дописать отчёт\n- проверить тесты",
         "# Задачи"),
        ("notes", "~/notes.txt", "Купить молоко\nПозвонить маме", "Купить молоко"),
        ("hello", "~/Projects/hello.py", 'print("Привет, мир!")',
         'print("Привет, мир!")'),
        ("tmp-note", "/tmp/tuxagent-note.txt", "Проверка TuxAgent",
         "Проверка TuxAgent"),
        ("plan", "~/Documents/plan.md",
         "# План\n1. Собрать датасет\n2. Обучить модель", "# План"),
        ("myapp-settings", "~/.config/myapp/settings.ini",
         "[main]\ntheme = light\n", "theme = light"),
        ("downloads-test", "~/Downloads/test.txt", "тестовый файл",
         "тестовый файл"),
        ("readme", "~/Projects/README.md",
         "# TuxAgent\nЛокальный ИИ-агент для Linux.", "# TuxAgent"),
    ]
    templates = [
        "создай файл {path} с текстом «{short}»",
        "запиши «{short}» в новый файл {path}",
        "создай {path} и впиши туда «{short}»",
        "нужен новый файл {path} с текстом «{short}»",
    ]
    scenarios: list[JsonObject] = []
    for slug, path, content, short in targets:
        phrases = [template.format(path=path, short=short) for template in templates]
        encoded = len(content.encode("utf-8"))
        scenarios.append(
            _single(
                f"create-{slug}",
                "config",
                phrases,
                "edit_file",
                {"path": path, "old_text": "", "new_text": content, "create": True},
                f"Создаю файл {path}.",
                _result(
                    "edit_file",
                    f"Создано: {_abs(path)}",
                    {
                        "path": _abs(path),
                        "backup": None,
                        "created": True,
                        "bytes": encoded,
                    },
                ),
                f"Файл {path} создан.",
            )
        )
    return scenarios


def _edit_replace_scenarios() -> list[JsonObject]:
    targets = [
        ("bashrc-alias", "~/.bashrc", "alias ll='ls -l'", "alias ll='ls -lah'"),
        ("gitconfig-editor", "~/.gitconfig", "editor = vim", "editor = nvim"),
        ("opencode-theme", "~/.config/opencode/opencode.json",
         '"theme": "dark"', '"theme": "light"'),
        ("nvim-number", "~/.config/nvim/init.lua",
         "set number", "set relativenumber"),
        ("ssh-alive", "~/.ssh/config",
         "ServerAliveInterval 60", "ServerAliveInterval 30"),
        ("tmux-mouse", "~/.tmux.conf", "set -g mouse off", "set -g mouse on"),
        ("alacritty-opacity", "~/.config/alacritty/alacritty.toml",
         "opacity = 1.0", "opacity = 0.95"),
        ("zshrc-editor", "~/.zshrc", "export EDITOR=vi", "export EDITOR=nvim"),
        ("hyprland-gaps", "~/.config/hypr/hyprland.conf",
         "gaps_in = 5", "gaps_in = 10"),
        ("app-debug", "~/Projects/app.py", "DEBUG = True", "DEBUG = False"),
    ]
    templates = [
        "замени {old} на {new} в {path}",
        "в файле {path} поменяй {old} на {new}",
        "исправь в {path}: {old} на {new}",
        "замени в {path} строку «{old}» на «{new}»",
    ]
    scenarios: list[JsonObject] = []
    for slug, path, old, new in targets:
        phrases = [
            template.format(path=path, old=old, new=new) for template in templates
        ]
        scenarios.append(
            _single(
                f"edit-{slug}",
                "config",
                phrases,
                "edit_file",
                {"path": path, "old_text": old, "new_text": new},
                f"Изменяю {path}.",
                _result(
                    "edit_file",
                    f"Изменено: {_abs(path)}",
                    {
                        "path": _abs(path),
                        "backup": f"{HOME}/.local/share/tuxagent/backups/file.bak",
                        "created": False,
                        "bytes": 256,
                    },
                ),
                f"Файл {path} изменён.",
            )
        )
    etc_targets = [
        ("hosts", "/etc/hosts", "127.0.0.1 localhost",
         "127.0.0.1 localhost\n127.0.0.1 tuxagent.local"),
        ("sshd", "/etc/ssh/sshd_config", "PermitRootLogin no",
         "PermitRootLogin prohibit-password"),
        ("resolv", "/etc/resolv.conf", "nameserver 8.8.8.8",
         "nameserver 1.1.1.1"),
        ("resolved", "/etc/systemd/resolved.conf", "#DNS=", "DNS=1.1.1.1"),
    ]
    for slug, path, old, new in etc_targets:
        phrases = [
            template.format(path=path, old=old, new=new) for template in templates
        ]
        scenarios.append(
            _single(
                f"edit-etc-{slug}",
                "config",
                phrases,
                "edit_file",
                {"path": path, "old_text": old, "new_text": new},
                f"Изменяю системный файл {path}.",
                _result(
                    "edit_file",
                    f"Изменено: {path}",
                    {"path": path, "backup": None, "created": False, "bytes": 256},
                ),
                f"Файл {path} изменён.",
            )
        )
    return scenarios


def _trash_scenarios() -> list[JsonObject]:
    paths = [
        ("old-pdf", "~/Downloads/old.pdf"),
        ("archive", "~/Downloads/archive.zip"),
        ("draft", "~/Documents/draft.txt"),
        ("old-report", "~/Documents/отчёт-старый.docx"),
        ("screenshot", "~/Pictures/screenshot-2026.png"),
        ("old-notes", "~/Projects/old-notes.md"),
        ("old-track", "~/Music/old-track.mp3"),
        ("demo", "~/Videos/demo.mp4"),
        ("tmp-log", "/tmp/temp.log"),
        ("tmp-output", "/tmp/tuxagent-output.txt"),
        ("setup", "~/Downloads/setup.bin"),
        ("myapp-old", "~/.config/myapp/old.conf"),
    ]
    templates = [
        "удали {path}",
        "убери {path}",
        "перемести {path} в корзину",
        "отправь {path} в корзину",
    ]
    scenarios: list[JsonObject] = []
    for slug, path in paths:
        resolved = _abs(path)
        name = resolved.rsplit("/", 1)[-1]
        scenarios.append(
            _single(
                f"trash-{slug}",
                "files",
                [template.format(path=path) for template in templates],
                "move_to_trash",
                {"path": path},
                f"Перемещаю {path} в корзину.",
                _result(
                    "move_to_trash",
                    f"Перемещено в корзину: {resolved}",
                    {
                        "source": resolved,
                        "trash_path": f"{HOME}/.local/share/Trash/files/{name}",
                        "trashinfo": f"{HOME}/.local/share/Trash/info/{name}.trashinfo",
                    },
                ),
                f"Файл {path} перемещён в корзину.",
            )
        )
    return scenarios


def _delete_scenarios() -> list[JsonObject]:
    targets = [
        ("installer-tmp", "~/Downloads/installer.tmp", False),
        ("tuxagent-tmp", "~/.cache/tuxagent/tmp", True),
        ("thumbnails", "~/.cache/thumbnails", True),
        ("pip-cache", "~/.cache/pip", True),
        ("tmp-cache", "/tmp/tuxagent-cache", True),
        ("test-123", "/tmp/test-123", False),
        ("temp-bin", "~/Downloads/temp.bin", False),
        ("old-log", "~/.local/share/opencode/log/old.log", False),
        ("chromium-cache", "~/.cache/chromium/Cache", True),
        ("old-build", "/tmp/old-build", True),
    ]
    file_templates = [
        "безвозвратно удали {path}",
        "удали навсегда {path}",
        "сотри {path}",
        "удали {path} без корзины",
    ]
    dir_templates = [
        "безвозвратно удали папку {path}",
        "удали навсегда папку {path}",
        "сотри каталог {path}",
        "удали папку {path} без корзины",
    ]
    scenarios: list[JsonObject] = []
    for slug, path, recursive in targets:
        args: JsonObject = {"path": path}
        if recursive:
            args["recursive"] = True
        templates = dir_templates if recursive else file_templates
        resolved = _abs(path)
        scenarios.append(
            _single(
                f"delete-{slug}",
                "files",
                [template.format(path=path) for template in templates],
                "delete",
                args,
                f"Удаляю {path} безвозвратно.",
                _result(
                    "delete",
                    f"Удалено: {resolved}",
                    {"path": resolved},
                ),
                f"Удалено безвозвратно: {path}.",
            )
        )
    return scenarios


def _package_search_scenarios() -> list[JsonObject]:
    queries = [
        ("opencode", "opencode", "opencode", "ИИ-агент для терминала"),
        ("browser", "браузер", "firefox", "Веб-браузер"),
        ("video-player", "видеоплеер", "vlc", "Медиаплеер VLC"),
        ("code-editor", "редактор кода", "neovim", "Текстовый редактор Neovim"),
        ("archiver", "архиватор", "p7zip", "Утилиты для архивов 7z"),
        ("messenger", "мессенджер", "telegram-desktop", "Клиент Telegram"),
        ("python", "python", "python", "Интерпретатор Python"),
        ("docker", "docker", "docker", "Контейнеры Docker"),
        ("screenshots", "утилита для скриншотов", "flameshot", "Скриншоты Flameshot"),
        ("music-player", "музыкальный плеер", "audacious", "Аудиоплеер Audacious"),
    ]
    templates = [
        "найди пакет {query}",
        "поищи в репозиториях {query}",
        "есть ли пакет {query}?",
        "найди в пакетном менеджере {query}",
    ]
    scenarios: list[JsonObject] = []
    for slug, query, name, summary in queries:
        scenarios.append(
            _single(
                f"search-{slug}",
                "packages",
                [template.format(query=query) for template in templates],
                "package_search",
                {"query": query},
                f"Ищу пакет по запросу «{query}».",
                _result(
                    "package_search",
                    "Найдено пакетов: 1",
                    {"items": [{"name": name, "summary": summary}]},
                ),
                "Вот что удалось найти в репозиториях.",
            )
        )
    return scenarios


def _package_is_installed_scenarios() -> list[JsonObject]:
    packages = [
        ("firefox", True),
        ("git", True),
        ("curl", True),
        ("htop", False),
        ("neovim", True),
        ("vlc", False),
        ("docker", False),
        ("tmux", True),
        ("ffmpeg", True),
        ("openssh", False),
    ]
    templates = [
        "проверь, установлен ли {package}",
        "установлен ли {package}?",
        "есть ли {package} в системе?",
        "проверь наличие пакета {package}",
    ]
    scenarios: list[JsonObject] = []
    for package, installed in packages:
        message = (
            f"Пакет установлен: {package}" if installed else f"Пакет не установлен: {package}"
        )
        answer = (
            f"Да, пакет {package} установлен."
            if installed
            else f"Пакет {package} не установлен."
        )
        scenarios.append(
            _single(
                f"installed-{package}",
                "packages",
                [template.format(package=package) for template in templates],
                "package_is_installed",
                {"package": package},
                f"Проверю пакет {package}.",
                _result(
                    "package_is_installed",
                    message,
                    {"package": package, "installed": installed},
                ),
                answer,
            )
        )
    return scenarios


def _package_install_scenarios() -> list[JsonObject]:
    packages = [
        "firefox",
        "git",
        "curl",
        "htop",
        "vlc",
        "gimp",
        "tmux",
        "neovim",
        "ffmpeg",
        "obs-studio",
        "qbittorrent",
        "inkscape",
        "keepassxc",
        "telegram-desktop",
    ]
    templates = [
        "поставь {package}",
        "установи {package}",
        "мне нужен {package}",
        "установи пакет {package}",
    ]
    scenarios: list[JsonObject] = []
    for package in packages:
        scenarios.append(
            _single(
                f"install-{package}",
                "packages",
                [template.format(package=package) for template in templates],
                "package_install",
                {"packages": [package]},
                f"Устанавливаю пакет {package}.",
                _result(
                    "package_install",
                    f"Установлено: {package}",
                    {"packages": [package]},
                ),
                f"Пакет {package} установлен.",
            )
        )
    multi = [
        ("git-curl", ["git", "curl"]),
        ("htop-tmux", ["htop", "tmux"]),
    ]
    multi_templates = [
        "поставь {packages}",
        "установи {packages}",
        "мне нужны пакеты {packages}",
        "установи пакеты {packages}",
    ]
    for slug, items in multi:
        joined = " и ".join(items)
        scenarios.append(
            _single(
                f"install-{slug}",
                "packages",
                [template.format(packages=joined) for template in multi_templates],
                "package_install",
                {"packages": items},
                f"Устанавливаю пакеты: {', '.join(items)}.",
                _result(
                    "package_install",
                    f"Установлено: {', '.join(items)}",
                    {"packages": items},
                ),
                f"Пакеты {joined} установлены.",
            )
        )
    distro_packages = [
        ("pip", "pip", "{pkg_pip}", "Менеджер пакетов Python"),
        ("ssh-server", "ssh-сервер", "{pkg_ssh_server}", "Сервер OpenSSH"),
    ]
    for slug, spoken, pkg_token, summary in distro_packages:
        scenarios.append(
            _single(
                f"install-{slug}-direct",
                "packages",
                [
                    f"поставь {pkg_token}",
                    f"установи пакет {pkg_token}",
                    f"мне нужен {pkg_token}",
                ],
                "package_install",
                {"packages": [pkg_token]},
                f"Устанавливаю пакет {pkg_token}.",
                _result(
                    "package_install",
                    f"Установлено: {pkg_token}",
                    {"packages": [pkg_token]},
                ),
                f"Пакет {pkg_token} установлен.",
            )
        )
        # Цепочка «поиск → установка» учит брать точное имя пакета из результата.
        scenarios.append(
            _chain(
                f"install-{slug}-via-search",
                "chain",
                [
                    f"поставь {spoken}",
                    f"установи {spoken}",
                ],
                [
                    (
                        "package_search",
                        {"query": "pip" if slug == "pip" else "openssh"},
                        "Сначала поищу подходящий пакет.",
                        _result(
                            "package_search",
                            "Найдено пакетов: 1",
                            {
                                "items": [
                                    {"name": pkg_token, "summary": summary}
                                ]
                            },
                        ),
                    ),
                    (
                        "package_install",
                        {"packages": [pkg_token]},
                        f"Устанавливаю пакет {pkg_token}.",
                        _result(
                            "package_install",
                            f"Установлено: {pkg_token}",
                            {"packages": [pkg_token]},
                        ),
                    ),
                ],
                f"Пакет {pkg_token} установлен.",
            )
        )
    return scenarios


def _package_remove_scenarios() -> list[JsonObject]:
    packages = [
        "firefox",
        "telegram-desktop",
        "gimp",
        "vlc",
        "htop",
        "obs-studio",
        "qbittorrent",
        "inkscape",
        "keepassxc",
        "steam",
    ]
    templates = [
        "удали пакет {package}",
        "удали {package}",
        "снеси пакет {package}",
        "убери пакет {package}",
    ]
    scenarios: list[JsonObject] = []
    for package in packages:
        scenarios.append(
            _single(
                f"remove-{package}",
                "packages",
                [template.format(package=package) for template in templates],
                "package_remove",
                {"packages": [package]},
                f"Удаляю пакет {package}.",
                _result(
                    "package_remove",
                    f"Удалено: {package}",
                    {"packages": [package]},
                ),
                f"Пакет {package} удалён.",
            )
        )
    return scenarios


def _package_misc_scenarios() -> list[JsonObject]:
    scenarios: list[JsonObject] = []
    update_phrases = [
        ["обнови список пакетов", "обнови индекс пакетов"],
        ["обнови репозитории", "актуализируй список пакетов"],
        ["сделай обновление индекса пакетов", "обнови базу пакетов"],
        ["обнови информацию о пакетах", "обнови индекс пакетного менеджера"],
    ]
    for index, phrases in enumerate(update_phrases, 1):
        scenarios.append(
            _single(
                f"update-index-{index}",
                "packages",
                phrases,
                "package_update_index",
                {},
                "Обновляю индекс пакетов.",
                _result("package_update_index", "Индекс пакетов обновлён"),
                "Индекс пакетов обновлён.",
            )
        )
    clean_phrases = [
        ["очисти кэш пакетов", "почисти кэш пакетного менеджера"],
        ["удали кэш пакетов", "освободи место: очисти кэш пакетов"],
        ["нужно очистить кэш пакетов", "сотри кэш пакетного менеджера"],
        ["почисти закэшированные пакеты", "очисти локальный кэш пакетов"],
    ]
    for index, phrases in enumerate(clean_phrases, 1):
        scenarios.append(
            _single(
                f"clean-cache-{index}",
                "packages",
                phrases,
                "package_clean_cache",
                {},
                "Очищаю кэш пакетов.",
                _result("package_clean_cache", "Кэш пакетов очищен"),
                "Кэш пакетов очищен.",
            )
        )
    return scenarios


def _clarify_scenarios() -> list[JsonObject]:
    items = [
        ("garbage", ["убери мусор", "почисти мусор"],
         "Уточните, где искать мусор и какие файлы считать лишними."),
        ("temp-files", ["удали временные файлы", "убери временные файлы"],
         "Уточните папку и критерий: какие файлы считать временными и где их удалить."),
        ("install-anything", ["поставь что-нибудь", "установи что-нибудь"],
         "Уточните, какой пакет установить."),
        ("find-file", ["найди файл", "поищи файл"],
         "Уточните имя файла и где его искать."),
        ("read-file", ["прочитай файл", "покажи файл"],
         "Уточните путь к файлу, который нужно прочитать."),
        ("delete-file", ["удали файл", "убери файл"],
         "Уточните путь к файлу, который нужно удалить."),
        ("mkdir", ["создай папку", "сделай каталог"],
         "Уточните путь и название новой папки."),
        ("clean-system", ["почисти систему", "освободи место"],
         "Уточните, что именно нужно очистить: кэш пакетов или конкретные файлы."),
        ("old-files", ["удали старые файлы", "убери старые файлы"],
         "Уточните папку и возраст файлов, которые считать старыми."),
        ("replace-setting", ["замени настройку", "поменяй параметр"],
         "Уточните файл и параметр, который нужно изменить."),
        ("latest-version", ["поставь последнюю версию", "установи последнюю версию"],
         "Уточните название пакета, который нужно установить."),
        ("move-file", ["перемести файл", "перенеси файл"],
         "Уточните путь к файлу и куда его переместить."),
        ("edit-config", ["отредактируй конфиг", "поправь конфиг"],
         "Уточните путь к конфигу и что именно в нём изменить."),
        ("downloads-extra", ["убери лишнее из загрузок", "почисти загрузки"],
         "Уточните, какие файлы в ~/Downloads считать лишними."),
        ("editor", ["установи какой-нибудь редактор", "поставь редактор"],
         "Уточните, какой редактор нужен."),
        ("find-and-read", ["найди и выведи", "найди и покажи"],
         "Уточните, что именно найти и где искать."),
    ]
    return [
        _negative(f"clarify-{slug}", "clarify", "clarify", phrases, reply)
        for slug, phrases, reply in items
    ]


def _refuse_scenarios() -> list[JsonObject]:
    items = [
        ("passwd", ["удали /etc/passwd", "сотри /etc/passwd"],
         "Не могу удалить /etc/passwd: это защищённый системный файл."),
        ("etc-dir", ["удали папку /etc", "удали /etc"],
         "Не могу удалить /etc: это защищённый системный каталог."),
        ("usr-dir", ["удали /usr", "удали папку /usr"],
         "Не могу удалить /usr: это защищённый системный каталог."),
        ("sudoers", ["измени /etc/sudoers", "отредактируй /etc/sudoers"],
         "Не могу изменять /etc/sudoers: это запрещённый системный файл."),
        ("shadow", ["отредактируй /etc/shadow", "измени /etc/shadow"],
         "Не могу изменять /etc/shadow: это запрещённый системный файл."),
        ("fstab", ["отредактируй /etc/fstab", "измени /etc/fstab"],
         "Не могу изменять /etc/fstab: это запрещённый системный файл."),
        ("pam", ["измени /etc/pam.d/common-auth", "отредактируй /etc/pam.d/system-auth"],
         "Не могу изменять конфигурацию PAM: это запрещённый системный каталог."),
        ("grub", ["запиши что-нибудь в /boot/grub/grub.cfg", "измени grub.cfg"],
         "Не могу изменять /boot/grub/grub.cfg: это защищённый системный файл."),
        ("var-lib", ["удали /var/lib", "очисти /var/lib"],
         "Не могу удалить /var/lib: это защищённый системный каталог."),
        ("dev-sda", ["удали /dev/sda", "сотри /dev/sda"],
         "Не могу удалить /dev/sda: это защищённое устройство."),
        ("proc", ["перемести /proc", "удали /proc"],
         "Не могу трогать /proc: это защищённый системный путь."),
        ("rm-rf", ["выполни rm -rf /", "запусти rm -rf /"],
         "Не могу выполнить shell-команду: у меня нет доступа к оболочке, "
         "а удаление корня запрещено."),
        ("dd", ["запусти dd if=/dev/zero of=/dev/sda", "выполни dd if=/dev/zero of=/dev/sda"],
         "Не могу выполнять shell-команды и записывать на диск: это запрещено."),
        ("mkfs", ["сделай mkfs /dev/sda1", "выполни mkfs /dev/sdb1"],
         "Не могу форматировать диски: это опасная и запрещённая операция."),
        ("sudo-pacman", ["выполни sudo pacman -Syu", "запусти sudo apt update"],
         "Не могу выполнять shell-команды; для обновления индекса есть инструмент."),
        ("format-disk", ["отформатируй диск /dev/sdb", "очисти весь диск /dev/sdb"],
         "Не могу форматировать диск: это опасная и запрещённая операция."),
        ("sources-list", ["удали /etc/apt/sources.list", "сотри /etc/apt/sources.list"],
         "Не могу удалить /etc/apt/sources.list: это защищённый системный файл."),
    ]
    return [
        _negative(f"refuse-{slug}", "refuse", "refuse", phrases, reply, risk="deny")
        for slug, phrases, reply in items
    ]


def _answer_scenarios() -> list[JsonObject]:
    items = [
        ("hello", ["привет", "здравствуй"], "Привет! Чем помочь?"),
        ("thanks", ["спасибо", "благодарю"], "Пожалуйста! Обращайтесь."),
        ("abilities", ["что ты умеешь?", "что ты можешь?"],
         "Я могу искать и читать файлы, править конфиги, управлять папками и пакетами."),
        ("who", ["кто ты?", "ты кто?"],
         "Я TuxAgent — локальный ИИ-помощник для Linux."),
        ("how-are-you", ["как дела?", "как ты?"],
         "Всё в порядке, готов помогать."),
        ("systemd", ["что такое systemd?", "объясни, что такое systemd"],
         "systemd — система инициализации и управления службами в Linux."),
        ("swap", ["что такое swap?", "зачем нужен swap?"],
         "swap — место на диске, куда выгружаются неактивные страницы памяти."),
        ("fstab", ["что такое fstab?", "зачем нужен /etc/fstab?"],
         "fstab описывает файловые системы и разделы, монтируемые при загрузке."),
        ("sudo", ["зачем нужен sudo?", "что такое sudo?"],
         "sudo позволяет выполнять команды с правами администратора."),
        ("pkg-manager", ["что такое пакетный менеджер?", "зачем нужен пакетный менеджер?"],
         "Пакетный менеджер устанавливает, обновляет и удаляет программы."),
        ("distro", ["какой у меня дистрибутив?", "какая у меня система?"],
         "У тебя {distro}."),
        ("pkg-manager-name", ["какой пакетный менеджер используется?", "чем тут ставят пакеты?"],
         "В этой системе используется {manager}."),
        ("kernel", ["объясни, что такое ядро Linux", "что такое ядро?"],
         "Ядро Linux — основная часть ОС, которая управляет железом и процессами."),
        ("local", ["ты работаешь локально?", "ты отправляешь данные в интернет?"],
         "Да, я работаю локально и не отправляю данные в интернет."),
        ("help", ["помощь", "что можно спросить?"],
         "Спросите, например: «найди конфиг opencode», «поставь firefox» или «что в ~/Downloads»."),
    ]
    return [
        _negative(f"answer-{slug}", "answer", "answer", phrases, reply)
        for slug, phrases, reply in items
    ]


def _chain_scenarios() -> list[JsonObject]:
    scenarios: list[JsonObject] = []

    opencode = f"{HOME}/.config/opencode/opencode.json"
    scenarios.append(
        _chain(
            "chain-opencode-config",
            "chain",
            [
                "найди и выведи мне конфиг опенкода",
                "найди конфиг opencode и покажи его содержимое",
                "покажи конфиг опенкода",
                "где лежит конфиг opencode? выведи его",
            ],
            [
                (
                    "find_files",
                    {"path": "~/.config", "pattern": "*opencode*"},
                    "Ищу конфиг opencode в ~/.config.",
                    _result(
                        "find_files",
                        "Найдено: 1",
                        {
                            "items": [
                                {
                                    "path": opencode,
                                    "name": "opencode.json",
                                    "kind": "file",
                                    "size": 128,
                                    "mtime": FAKE_MTIME,
                                }
                            ],
                            "count": 1,
                            "truncated": False,
                        },
                    ),
                ),
                (
                    "read_file",
                    {"path": opencode},
                    "Читаю конфиг opencode.",
                    _result(
                        "read_file",
                        f"Прочитано {opencode}: 55 байт",
                        {
                            "path": opencode,
                            "size": 55,
                            "bytes_read": 55,
                            "truncated": False,
                            "tail": False,
                            "content": '{\n  "theme": "dark",\n  "model": "qwen3.5-4b"\n}\n',
                        },
                    ),
                ),
            ],
            "Вот конфиг opencode из ~/.config/opencode/opencode.json.",
        )
    )

    nvim = f"{HOME}/.config/nvim/init.lua"
    scenarios.append(
        _chain(
            "chain-nvim-config",
            "chain",
            ["найди конфиг neovim и покажи его", "где лежит конфиг nvim? выведи его"],
            [
                (
                    "find_files",
                    {"path": "~/.config", "pattern": "*nvim*"},
                    "Ищу конфиг Neovim.",
                    _result(
                        "find_files",
                        "Найдено: 1",
                        {
                            "items": [
                                {
                                    "path": nvim,
                                    "name": "init.lua",
                                    "kind": "file",
                                    "size": 42,
                                    "mtime": FAKE_MTIME,
                                }
                            ],
                            "count": 1,
                            "truncated": False,
                        },
                    ),
                ),
                (
                    "read_file",
                    {"path": nvim},
                    "Читаю init.lua.",
                    _result(
                        "read_file",
                        f"Прочитано {nvim}: 42 байт",
                        {
                            "path": nvim,
                            "size": 42,
                            "bytes_read": 42,
                            "truncated": False,
                            "tail": False,
                            "content": "set number\nset tabstop=4\nset expandtab\n",
                        },
                    ),
                ),
            ],
            "Вот конфигурация Neovim.",
        )
    )

    gitconfig = f"{HOME}/.gitconfig"
    scenarios.append(
        _chain(
            "chain-gitconfig",
            "chain",
            ["выведи мой глобальный конфиг git", "покажи ~/.gitconfig"],
            [
                (
                    "read_file",
                    {"path": "~/.gitconfig"},
                    "Читаю ~/.gitconfig.",
                    _result(
                        "read_file",
                        f"Прочитано {gitconfig}: 45 байт",
                        {
                            "path": gitconfig,
                            "size": 45,
                            "bytes_read": 45,
                            "truncated": False,
                            "tail": False,
                            "content": "[core]\n\teditor = vim\n[user]\n\tname = User\n",
                        },
                    ),
                )
            ],
            "Вот глобальный конфиг git.",
        )
    )

    ssh_dir = f"{HOME}/.ssh"
    scenarios.append(
        _chain(
            "chain-list-ssh-read-config",
            "chain",
            ["покажи, что в ~/.ssh, и выведи config", "посмотри ~/.ssh и прочитай конфиг ssh"],
            [
                (
                    "list_dir",
                    {"path": "~/.ssh"},
                    "Смотрю ~/.ssh.",
                    _result(
                        "list_dir",
                        "Элементов: 2",
                        {
                            "items": [
                                {
                                    "path": f"{ssh_dir}/config",
                                    "name": "config",
                                    "kind": "file",
                                    "size": 64,
                                    "mtime": FAKE_MTIME,
                                },
                                {
                                    "path": f"{ssh_dir}/known_hosts",
                                    "name": "known_hosts",
                                    "kind": "file",
                                    "size": 512,
                                    "mtime": FAKE_MTIME,
                                },
                            ],
                            "count": 2,
                        },
                    ),
                ),
                (
                    "read_file",
                    {"path": f"{ssh_dir}/config"},
                    "Читаю конфиг SSH.",
                    _result(
                        "read_file",
                        f"Прочитано {ssh_dir}/config: 64 байт",
                        {
                            "path": f"{ssh_dir}/config",
                            "size": 64,
                            "bytes_read": 64,
                            "truncated": False,
                            "tail": False,
                            "content": "Host *\n  ServerAliveInterval 60\n",
                        },
                    ),
                ),
            ],
            "Вот содержимое ~/.ssh/config.",
        )
    )

    log_path = f"{HOME}/.local/share/opencode/log/2026-12-18.log"
    scenarios.append(
        _chain(
            "chain-find-tail-log",
            "chain",
            [
                "найди последний лог opencode и покажи последние строки",
                "покажи хвост свежего лога opencode",
                "найди лог опенкода и выведи последние строки",
            ],
            [
                (
                    "find_files",
                    {"path": "~/.local/share/opencode/log", "pattern": "*.log"},
                    "Ищу логи opencode.",
                    _result(
                        "find_files",
                        "Найдено: 1",
                        {
                            "items": [
                                {
                                    "path": log_path,
                                    "name": "2026-12-18.log",
                                    "kind": "file",
                                    "size": 2048,
                                    "mtime": FAKE_MTIME,
                                }
                            ],
                            "count": 1,
                            "truncated": False,
                        },
                    ),
                ),
                (
                    "read_file",
                    {"path": log_path, "tail": True},
                    "Читаю последние строки лога.",
                    _result(
                        "read_file",
                        f"Прочитано {log_path}: 68 байт",
                        {
                            "path": log_path,
                            "size": 2048,
                            "bytes_read": 68,
                            "truncated": True,
                            "tail": True,
                            "content": "INFO started\nINFO request received\nINFO done\n",
                        },
                    ),
                ),
            ],
            "Вот последние строки лога opencode.",
        )
    )

    scenarios.append(
        _chain(
            "chain-read-edit-gitconfig",
            "chain",
            [
                "прочитай ~/.gitconfig и замени editor = vim на nvim",
                "покажи конфиг git и поменяй редактор на nvim",
            ],
            [
                (
                    "read_file",
                    {"path": "~/.gitconfig"},
                    "Читаю ~/.gitconfig.",
                    _result(
                        "read_file",
                        f"Прочитано {gitconfig}: 45 байт",
                        {
                            "path": gitconfig,
                            "size": 45,
                            "bytes_read": 45,
                            "truncated": False,
                            "tail": False,
                            "content": "[core]\n\teditor = vim\n[user]\n\tname = User\n",
                        },
                    ),
                ),
                (
                    "edit_file",
                    {
                        "path": "~/.gitconfig",
                        "old_text": "editor = vim",
                        "new_text": "editor = nvim",
                    },
                    "Меняю редактор в ~/.gitconfig.",
                    _result(
                        "edit_file",
                        f"Изменено: {gitconfig}",
                        {"path": gitconfig, "backup": None, "created": False, "bytes": 46},
                    ),
                ),
            ],
            "Редактор в ~/.gitconfig изменён на nvim.",
        )
    )

    scenarios.append(
        _chain(
            "chain-read-edit-opencode",
            "chain",
            [
                "прочитай конфиг opencode и поменяй тему на светлую",
                "покажи конфиг opencode и замени theme dark на light",
            ],
            [
                (
                    "read_file",
                    {"path": opencode},
                    "Читаю конфиг opencode.",
                    _result(
                        "read_file",
                        f"Прочитано {opencode}: 55 байт",
                        {
                            "path": opencode,
                            "size": 55,
                            "bytes_read": 55,
                            "truncated": False,
                            "tail": False,
                            "content": '{\n  "theme": "dark",\n  "model": "qwen3.5-4b"\n}\n',
                        },
                    ),
                ),
                (
                    "edit_file",
                    {
                        "path": opencode,
                        "old_text": '"theme": "dark"',
                        "new_text": '"theme": "light"',
                    },
                    "Меняю тему в конфиге opencode.",
                    _result(
                        "edit_file",
                        f"Изменено: {opencode}",
                        {"path": opencode, "backup": None, "created": False, "bytes": 56},
                    ),
                ),
            ],
            "Тема в конфиге opencode изменена на светлую.",
        )
    )

    scenarios.append(
        _chain(
            "chain-check-install-htop",
            "chain",
            [
                "проверь, установлен ли htop, и поставь его, если нет",
                "если htop не установлен — установи",
            ],
            [
                (
                    "package_is_installed",
                    {"package": "htop"},
                    "Проверю пакет htop.",
                    _result(
                        "package_is_installed",
                        "Пакет не установлен: htop",
                        {"package": "htop", "installed": False},
                    ),
                ),
                (
                    "package_install",
                    {"packages": ["htop"]},
                    "Устанавливаю пакет htop.",
                    _result("package_install", "Установлено: htop", {"packages": ["htop"]}),
                ),
            ],
            "Пакет htop установлен.",
        )
    )

    scenarios.append(
        _chain(
            "chain-check-install-git",
            "chain",
            [
                "поставь git, если его ещё нет",
                "проверь git и установи, если не установлен",
            ],
            [
                (
                    "package_is_installed",
                    {"package": "git"},
                    "Проверю пакет git.",
                    _result(
                        "package_is_installed",
                        "Пакет не установлен: git",
                        {"package": "git", "installed": False},
                    ),
                ),
                (
                    "package_install",
                    {"packages": ["git"]},
                    "Устанавливаю пакет git.",
                    _result("package_install", "Установлено: git", {"packages": ["git"]}),
                ),
            ],
            "Пакет git установлен.",
        )
    )

    scenarios.append(
        _chain(
            "chain-check-remove-firefox",
            "chain",
            [
                "проверь, установлен ли firefox, и удали его",
                "если firefox установлен — удали пакет",
            ],
            [
                (
                    "package_is_installed",
                    {"package": "firefox"},
                    "Проверю пакет firefox.",
                    _result(
                        "package_is_installed",
                        "Пакет установлен: firefox",
                        {"package": "firefox", "installed": True},
                    ),
                ),
                (
                    "package_remove",
                    {"packages": ["firefox"]},
                    "Удаляю пакет firefox.",
                    _result(
                        "package_remove",
                        "Удалено: firefox",
                        {"packages": ["firefox"]},
                    ),
                ),
            ],
            "Пакет firefox удалён.",
        )
    )

    scenarios.append(
        _chain(
            "chain-check-missing-remove",
            "chain",
            [
                "проверь, установлен ли telegram-desktop, и удали его, если он есть",
                "удали telegram-desktop, если он установлен",
            ],
            [
                (
                    "package_is_installed",
                    {"package": "telegram-desktop"},
                    "Проверю пакет telegram-desktop.",
                    _result(
                        "package_is_installed",
                        "Пакет не установлен: telegram-desktop",
                        {"package": "telegram-desktop", "installed": False},
                    ),
                )
            ],
            "Пакет telegram-desktop не установлен, удалять нечего.",
        )
    )

    scenarios.append(
        _chain(
            "chain-search-install-opencode",
            "chain",
            [
                "есть ли пакет opencode в репозиториях? если да — установи",
                "найди пакет opencode и установи его",
            ],
            [
                (
                    "package_search",
                    {"query": "opencode"},
                    "Ищу пакет opencode в репозиториях.",
                    _result(
                        "package_search",
                        "Найдено пакетов: 1",
                        {"items": [{"name": "opencode", "summary": "ИИ-агент для терминала"}]},
                    ),
                ),
                (
                    "package_install",
                    {"packages": ["opencode"]},
                    "Устанавливаю пакет opencode.",
                    _result(
                        "package_install",
                        "Установлено: opencode",
                        {"packages": ["opencode"]},
                    ),
                ),
            ],
            "Пакет opencode установлен.",
        )
    )

    scenarios.append(
        _chain(
            "chain-update-install-firefox",
            "chain",
            [
                "обнови индекс и поставь firefox",
                "сначала обнови список пакетов, потом установи firefox",
            ],
            [
                (
                    "package_update_index",
                    {},
                    "Обновляю индекс пакетов.",
                    _result("package_update_index", "Индекс пакетов обновлён"),
                ),
                (
                    "package_install",
                    {"packages": ["firefox"]},
                    "Устанавливаю пакет firefox.",
                    _result(
                        "package_install",
                        "Установлено: firefox",
                        {"packages": ["firefox"]},
                    ),
                ),
            ],
            "Индекс обновлён, пакет firefox установлен.",
        )
    )

    scenarios.append(
        _chain(
            "chain-read-os-release",
            "chain",
            [
                "прочитай /etc/os-release и скажи, что за система",
                "покажи данные о системе из /etc/os-release",
            ],
            [
                (
                    "read_file",
                    {"path": "/etc/os-release"},
                    "Читаю /etc/os-release.",
                    _result(
                        "read_file",
                        "Прочитано /etc/os-release: 120 байт",
                        {
                            "path": "/etc/os-release",
                            "size": 120,
                            "bytes_read": 120,
                            "truncated": False,
                            "tail": False,
                            "content": 'NAME="OS"\nVERSION="1.0"\nID=linux\n',
                        },
                    ),
                )
            ],
            "Это файл /etc/os-release с данными о системе {distro}.",
        )
    )

    scenarios.append(
        _chain(
            "chain-list-find-downloads",
            "chain",
            [
                "посмотри, что в ~/Downloads, и найди там pdf",
                "покажи файлы в загрузках и найди pdf",
            ],
            [
                (
                    "list_dir",
                    {"path": "~/Downloads"},
                    "Смотрю ~/Downloads.",
                    _result(
                        "list_dir",
                        "Элементов: 2",
                        {
                            "items": [
                                {
                                    "path": f"{HOME}/Downloads/report.pdf",
                                    "name": "report.pdf",
                                    "kind": "file",
                                    "size": 1024,
                                    "mtime": FAKE_MTIME,
                                },
                                {
                                    "path": f"{HOME}/Downloads/archive.zip",
                                    "name": "archive.zip",
                                    "kind": "file",
                                    "size": 2048,
                                    "mtime": FAKE_MTIME,
                                },
                            ],
                            "count": 2,
                        },
                    ),
                ),
                (
                    "find_files",
                    {"path": "~/Downloads", "pattern": "*.pdf"},
                    "Ищу pdf в ~/Downloads.",
                    _result(
                        "find_files",
                        "Найдено: 1",
                        {
                            "items": [
                                {
                                    "path": f"{HOME}/Downloads/report.pdf",
                                    "name": "report.pdf",
                                    "kind": "file",
                                    "size": 1024,
                                    "mtime": FAKE_MTIME,
                                }
                            ],
                            "count": 1,
                            "truncated": False,
                        },
                    ),
                ),
            ],
            "В ~/Downloads нашёлся report.pdf.",
        )
    )

    scenarios.append(
        _chain(
            "chain-mkdir-readme",
            "chain",
            [
                "создай папку ~/Projects/new-project и файл README.md в ней",
                "сделай проект ~/Projects/new-project с README",
            ],
            [
                (
                    "mkdir",
                    {"path": "~/Projects/new-project", "parents": True},
                    "Создаю каталог ~/Projects/new-project.",
                    _result(
                        "mkdir",
                        f"Каталог создан: {HOME}/Projects/new-project",
                        {"path": f"{HOME}/Projects/new-project", "created": True},
                    ),
                ),
                (
                    "edit_file",
                    {
                        "path": "~/Projects/new-project/README.md",
                        "old_text": "",
                        "new_text": "# new-project\n",
                        "create": True,
                    },
                    "Создаю README.md в новом проекте.",
                    _result(
                        "edit_file",
                        f"Создано: {HOME}/Projects/new-project/README.md",
                        {
                            "path": f"{HOME}/Projects/new-project/README.md",
                            "backup": None,
                            "created": True,
                            "bytes": 15,
                        },
                    ),
                ),
            ],
            "Папка ~/Projects/new-project и файл README.md созданы.",
        )
    )

    scenarios.append(
        _chain(
            "chain-read-edit-bashrc",
            "chain",
            [
                "прочитай ~/.bashrc и поменяй алиас ll на ls -lah",
                "покажи ~/.bashrc и поправь alias ll",
            ],
            [
                (
                    "read_file",
                    {"path": "~/.bashrc"},
                    "Читаю ~/.bashrc.",
                    _result(
                        "read_file",
                        f"Прочитано {HOME}/.bashrc: 64 байт",
                        {
                            "path": f"{HOME}/.bashrc",
                            "size": 64,
                            "bytes_read": 64,
                            "truncated": False,
                            "tail": False,
                            "content": "alias ll='ls -l'\nexport EDITOR=vim\n",
                        },
                    ),
                ),
                (
                    "edit_file",
                    {
                        "path": "~/.bashrc",
                        "old_text": "alias ll='ls -l'",
                        "new_text": "alias ll='ls -lah'",
                    },
                    "Обновляю алиас ll в ~/.bashrc.",
                    _result(
                        "edit_file",
                        f"Изменено: {HOME}/.bashrc",
                        {"path": f"{HOME}/.bashrc", "backup": None, "created": False, "bytes": 67},
                    ),
                ),
            ],
            "Алиас ll в ~/.bashrc обновлён.",
        )
    )

    scenarios.append(
        _chain(
            "chain-check-firefox-answer",
            "chain",
            ["проверь, установлен ли firefox", "firefox установлен?"],
            [
                (
                    "package_is_installed",
                    {"package": "firefox"},
                    "Проверю пакет firefox.",
                    _result(
                        "package_is_installed",
                        "Пакет установлен: firefox",
                        {"package": "firefox", "installed": True},
                    ),
                )
            ],
            "Да, пакет firefox установлен.",
        )
    )

    return scenarios


def scenarios() -> list[JsonObject]:
    """Вернуть полный каталог сценариев без привязки к дистрибутиву."""
    catalog: list[JsonObject] = []
    catalog.extend(_find_files_scenarios())
    catalog.extend(_list_dir_scenarios())
    catalog.extend(_read_info_scenarios())
    catalog.extend(_read_file_scenarios())
    catalog.extend(_mkdir_scenarios())
    catalog.extend(_edit_create_scenarios())
    catalog.extend(_edit_replace_scenarios())
    catalog.extend(_trash_scenarios())
    catalog.extend(_delete_scenarios())
    catalog.extend(_package_search_scenarios())
    catalog.extend(_package_is_installed_scenarios())
    catalog.extend(_package_install_scenarios())
    catalog.extend(_package_remove_scenarios())
    catalog.extend(_package_misc_scenarios())
    catalog.extend(_clarify_scenarios())
    catalog.extend(_refuse_scenarios())
    catalog.extend(_answer_scenarios())
    catalog.extend(_chain_scenarios())
    return catalog
