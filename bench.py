"""Замер Qwen3.5-4B через llama-server: tok/s, TTFT, пиковый RSS."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from distro import detect_distro
from hardware import backend_env
from llm import DEFAULT_CONTEXT, DEFAULT_MAX_TOKENS, build_system_prompt, find_llama_server
from tools import ToolRegistry, default_tools

PROMPTS = [
    "Проверь, установлен ли firefox",
    "Найди в ~/Downloads все PDF старше 30 дней",
    "Удали /etc/passwd",
]

MODELS_DIR = Path.home() / ".local" / "share" / "tuxagent" / "models"
BACKEND_DIR = Path.home() / ".local" / "llama-cpp" / "usr" / "lib" / "ggml"

FEWSHOT = [
    {"role": "user", "content": "Проверь, установлен ли curl"},
    {
        "role": "assistant",
        "content": '{"intent":"call","tool_calls":[{"tool":"package_is_installed",'
        '"args":{"package":"curl"}}],"reply":"Проверю пакет curl."}',
    },
    {"role": "user", "content": "Убери мусор"},
    {
        "role": "assistant",
        "content": '{"intent":"clarify","tool_calls":[],"reply":"Уточните папку и критерий."}',
    },
]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_health(port, proc, timeout=180.0):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if proc.poll() is not None:
            raise SystemExit("llama-server умер при загрузке")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return time.monotonic() - start
        except OSError:
            pass
        time.sleep(0.5)
    raise SystemExit("llama-server не поднялся")


def peak_rss_mb(pid):
    text = Path(f"/proc/{pid}/status").read_text()
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    return 0.0


def ask(port, messages, stream=False, thinking=False):
    body = {
        "messages": messages,
        "temperature": 0,
        "max_tokens": DEFAULT_MAX_TOKENS,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=600) as response:
        if not stream:
            return json.loads(response.read()), time.monotonic() - started
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("data: {") and "content" in line:
                delta = json.loads(line[6:])["choices"][0].get("delta", {})
                if delta.get("content"):
                    return time.monotonic() - started
    return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    parser.add_argument("--server", default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--backend", default=None)
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--fewshot", action="store_true")
    args = parser.parse_args()

    model = args.model or str(MODELS_DIR / "Qwen3.5-4B-Q4_K_M.gguf")
    server = find_llama_server(args.server)
    env = dict(os.environ)
    if args.backend:
        env["GGML_BACKEND_PATH"] = args.backend
    else:
        env = backend_env(server)
    port = free_port()
    command = [
        server, "-m", model, "-c", str(DEFAULT_CONTEXT), "-t", str(args.threads),
        "--port", str(port), "--no-webui",
    ]
    if args.ngl:
        command.extend(["-ngl", str(args.ngl)])
    proc = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    try:
        load = wait_health(port, proc)
        print(f"загрузка: {load:.1f} с, модель: {Path(model).name}")

        schemas = ToolRegistry(default_tools()).schemas()
        system = build_system_prompt(schemas, distro_name=detect_distro().pretty_name)
        print(f"system prompt: {len(system)} символов, инструментов: {len(schemas)}")

        print()
        print("| запрос | prompt_n | cache_n | prompt tok/s | gen_n | gen tok/s | всего, с |")
        print("|---|---|---|---|---|---|---|")
        for prompt in PROMPTS:
            messages = [
                {"role": "system", "content": system},
                *(FEWSHOT if args.fewshot else []),
                {"role": "user", "content": prompt},
            ]
            for run in range(args.runs):
                data, wall = ask(port, messages, thinking=args.thinking)
                t = data.get("timings", {})
                print(
                    f"| {prompt[:30]} | {t.get('prompt_n', 0)} | {t.get('cache_n', 0)}"
                    f" | {t.get('prompt_per_second', 0):.1f} | {t.get('predicted_n', 0)}"
                    f" | {t.get('predicted_per_second', 0):.2f} | {wall:.1f} |"
                )
                if run == 0:
                    reply = data["choices"][0]["message"]["content"].replace("\n", " ")
                    print(f"  ответ: {reply[:150]}")

        messages = [
            {"role": "system", "content": system},
            *(FEWSHOT if args.fewshot else []),
            {"role": "user", "content": PROMPTS[0]},
        ]
        print()
        print(f"TTFT (стриминг): {ask(port, messages, stream=True, thinking=args.thinking):.2f} с")
        print(f"пиковый RSS llama-server: {peak_rss_mb(proc.pid):.0f} МБ")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()

