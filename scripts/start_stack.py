"""Связка на одной RTX 4090 у любого пользователя Windows: сторож игр (scripts/game_guard.py) + маршрутизатор.

  .venv\\Scripts\\python.exe scripts\\start_stack.py          поднять всё (маршрутизатор — в этом окне, Ctrl+C)
  .venv\\Scripts\\python.exe scripts\\start_stack.py stop     остановить STRATA и выгрузить судью
  .venv\\Scripts\\pythonw.exe scripts\\start_stack.py         без окна: автозапуск при входе любого пользователя
                                                          (scripts/install_autostart.ps1), журнал — logs/stack.txt

Судьёй и STRATA управляет сторож — один на машину (блокировка в общей папке STRATA). Обычный режим: судья грузится
первым и не выгружается, STRATA стартует с запасом STACK_RESERVE_MIB (замеры 14.12.2026, docs/PLAN.md); на время
игры — судья выгружен, STRATA с малым кэшем экспертов. Маршрутизатор запускается, когда STRATA ответила, и только
если порт 4000 свободен (одна копия на машину). Ключ API STRATA берётся из пресета и отдаётся маршрутизатору через
окружение, не через .env. В одном сеансе Windows — одна копия (мьютекс сеанса); перезапуск —
scripts/restart_stack.ps1, а не ручной запуск задачи Планировщика (он поднимает копии во всех открытых сеансах).
Настройки: JUDGE_MODEL (clef-q4-g16), LOCAL_MODEL, STACK_RESERVE_MIB (6500), STACK_CONTEXT (131072), STACK_VISION
(cpu: картинки читает процессор — замер 15.12), GUARD_* (scripts/game_guard.py), STRATA_CMD, STRATA_PRESET,
STRATA_STATE_ROOT. Контекст: Гермесу нужно от 64 000, OpenCode — длинные расшифровки; 131 072 стоит 0,3 ГБ и ~4%
скорости к 65 536 (замер 16.12, logs/inspect/strata-long-ctx131072.json).
"""
import json
import os
import socket
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "scripts"))
from router import server                                  # noqa: E402

server.load_env()
import strata_ctl as strata                                # noqa: E402
import game_guard                                          # noqa: E402
import session_lock                                        # noqa: E402

OLLAMA = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
JUDGE = os.environ.get("JUDGE_MODEL", "clef-q4-g16")
MODEL = os.environ.get("LOCAL_MODEL", "qwen4-35b-a3b-ud-iq4_xs")
STRATA_WAIT_S = 1800                                       # сторож поднимает STRATA (до 15 мин) после судьи и Ollama
NO_WINDOW = strata.NO_WINDOW


def say(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def post(path, body, timeout=300):
    request = urllib.request.Request(OLLAMA + path, json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def loaded():
    with urllib.request.urlopen(OLLAMA + "/api/ps", timeout=10) as response:
        return [m["name"] for m in json.load(response).get("models", [])]


def port_free(port=4000):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def start():
    """Связкой (судья, STRATA, игровой режим) управляет сторож — один на машину; маршрутизатор — у того,
    кто первым занял порт 4000. Пользователь без OpenCode получает только сторожа."""
    guard = game_guard.start_thread()
    for _ in range(STRATA_WAIT_S // 5):
        if strata.up():
            break
        time.sleep(5)
    else:
        say("STRATA не ответила за 30 минут — маршрутизатор всё равно запускаю")
    if not port_free():
        say("порт 4000 занят (маршрутизатор другой сессии) — здесь только сторож")
        guard.join()
        return
    os.environ.update(JUDGE_MODEL=JUDGE, LOCAL_MODEL=MODEL, LOCAL_BASE_URL=strata.BASE, LOCAL_API_KEY=strata.key())
    server.main()


def stop():
    strata.run(["launch", "--stop", "--preset", strata.PRESET, "--no-tui"],
                   capture_output=True, timeout=300, creationflags=NO_WINDOW)
    say("STRATA остановлена")
    if any(name.startswith(JUDGE) for name in loaded()):
        post("/api/generate", {"model": JUDGE, "keep_alive": 0}, timeout=120)
        say("судья выгружен")


if __name__ == "__main__":
    if sys.stdout is None:                                 # pythonw: окна нет — пишем в журнал
        (ROOT / "logs").mkdir(exist_ok=True)
        sys.stdout = sys.stderr = open(ROOT / "logs" / "stack.txt", "a", encoding="utf-8", buffering=1)
        say("автозапуск: старт")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["stop"]:
        stop()
    else:
        try:
            SESSION = session_lock.one_per_session()       # noqa: F841 — держим до конца процесса
        except OSError as error:                           # без мьютекса связка важнее защиты от второй копии
            say(f"мьютекс сеанса не создан ({error}) — запускаюсь без защиты от второй копии")
            SESSION = True
        if SESSION is None:
            say("в этом сеансе связка уже запущена — вторая копия выходит")
            sys.exit(0)
        start()
