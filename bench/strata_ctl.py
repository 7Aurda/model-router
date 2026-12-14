"""Запуск и остановка сервера STRATA для замеров (OpenAI-совместимый API).

Настройки — переменные окружения: STRATA_BASE_URL (http://127.0.0.1:8090/v1), STRATA_CMD (путь к strata.cmd),
STRATA_PRESET (q4-iq4xs), STRATA_API_KEY (если не задан — ключ пресета из `strata launch --show-key`),
STRATA_STATE_ROOT (общая папка состояния: пресет, ключ, движок; по умолчанию E:\\AI_Engine\\strata-shared, если она есть —
тогда STRATA одна и та же у любого пользователя Windows; STRATA берёт её из LOCALAPPDATA, его и подменяем).
Журнал — функция say, которую замер может подменить.
"""
import json
import os
import re
import subprocess
import time
import urllib.request

BASE = os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8090/v1")
CMD = os.environ.get("STRATA_CMD", r"E:\AI_Engine\strata\terminal\current\bin\strata.cmd")
PRESET = os.environ.get("STRATA_PRESET", "q4-iq4xs")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)       # strata.cmd без мелькающей консоли (автозапуск из pythonw)
STATE_ROOT = os.environ.get("STRATA_STATE_ROOT") or (r"E:\AI_Engine\strata-shared"
                                                     if os.path.isdir(r"E:\AI_Engine\strata-shared\Strata") else "")


def env():
    """Окружение для strata.cmd: LOCALAPPDATA → общая папка (strata_control/paths.py state_base)."""
    e = os.environ.copy()
    if STATE_ROOT:
        e["LOCALAPPDATA"] = STATE_ROOT
    return e


def run(args, **kw):
    """strata.cmd с общей папкой состояния и без окна."""
    kw.setdefault("creationflags", NO_WINDOW)
    return subprocess.run([CMD, *args], env=env(), **kw)


def say(text):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}", flush=True)


_KEY = []


def key() -> str:
    """Ключ API пресета (включён 14.12.2026, чтобы Гермес из Docker проходил защиту STRATA от DNS rebinding).
    Сам ключ в журналы и вывод не печатается."""
    env = os.environ.get("STRATA_API_KEY")
    if env and env != "local":
        return env
    if not _KEY:
        out = run(["launch", "--preset", PRESET, "--show-key"], capture_output=True, text=True, timeout=60).stdout
        found = re.findall(r"[A-Za-z0-9_\-]{24,}", out)
        _KEY.append(found[-1] if found else "local")
    return _KEY[0]


def headers() -> dict:
    return {"Content-Type": "application/json", "Authorization": "Bearer " + key()}


def up() -> bool:
    try:
        req = urllib.request.Request(BASE + "/models", headers=headers())
        json.load(urllib.request.urlopen(req, timeout=5))
        return True
    except OSError:
        return False


def start() -> None:
    say("  STRATA: запуск пресета " + PRESET)
    run(["launch", "--preset", PRESET, "--yes", "--no-tui"], check=True,
                   capture_output=True, timeout=900)
    for _ in range(180):
        if up():
            say("  STRATA: отвечает")
            return
        time.sleep(5)
    raise SystemExit("STRATA не поднялась за 15 минут")


def stop() -> None:
    run(["launch", "--stop", "--preset", PRESET, "--no-tui"], capture_output=True, timeout=300)
    say("  STRATA: остановлена")
