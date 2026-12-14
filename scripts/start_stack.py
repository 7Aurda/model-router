"""Запуск связки на одной RTX 4090 в нужном порядке: судья → STRATA → маршрутизатор.

  .venv\\Scripts\\python.exe scripts\\start_stack.py          поднять всё (маршрутизатор — в этом окне, Ctrl+C)
  .venv\\Scripts\\python.exe scripts\\start_stack.py stop     остановить STRATA и выгрузить судью
  .venv\\Scripts\\pythonw.exe scripts\\start_stack.py         без окна: автозапуск при входе в Windows
                                                          (scripts/install_autostart.ps1), журнал — logs/stack.txt

Порядок обязателен (замеры 14.12.2026, docs/PLAN.md): судья грузится первым и не выгружается, STRATA стартует
с запасом видеопамяти STACK_RESERVE_MIB. Запас передаётся явно: настройки запуска STRATA переписывает любой
запуск с --set. Ключ API STRATA берётся из пресета и отдаётся маршрутизатору через окружение, не через .env.
Настройки: JUDGE_MODEL (clef-q4-g16), LOCAL_MODEL, STACK_RESERVE_MIB (6500), STACK_CONTEXT (65536),
STACK_VISION (cpu: картинки читает процессор, видеопамять не тратится — замер 15.12), STRATA_CMD, STRATA_PRESET. Контекст 65 536 нужен Гермесу (Hermes Agent требует от 64 000); стоит почти даром (замер 14.12).
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from router import policy, server                          # noqa: E402

server.load_env()
import strata_ctl as strata                                # noqa: E402

OLLAMA = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
JUDGE = os.environ.get("JUDGE_MODEL", "clef-q4-g16")
MODEL = os.environ.get("LOCAL_MODEL", "qwen4-35b-a3b-ud-iq4_xs")
RESERVE = int(os.environ.get("STACK_RESERVE_MIB") or 6500)
CONTEXT = int(os.environ.get("STACK_CONTEXT") or 65536)
VISION = os.environ.get("STACK_VISION") or "cpu"
NEEDED_MIB = 18000                                         # судья g16 + STRATA заняли 17,5 ГБ (замер 14.12)
OLLAMA_WAIT_S = 300                                        # при входе в Windows Ollama может подняться позже нас
NO_WINDOW = strata.NO_WINDOW


def say(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def post(path, body, timeout=300):
    request = urllib.request.Request(OLLAMA + path, json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True, creationflags=NO_WINDOW).stdout
    return int(out.split()[0])


def loaded():
    with urllib.request.urlopen(OLLAMA + "/api/ps", timeout=10) as response:
        return [m["name"] for m in json.load(response).get("models", [])]


def wait_ollama():
    for _ in range(OLLAMA_WAIT_S // 5):
        try:
            return loaded()
        except OSError:
            time.sleep(5)
    raise SystemExit(f"Ollama не ответила за {OLLAMA_WAIT_S} с")


def load_judge():
    post("/v1/systemone", {**policy.build_request("прогрев", JUDGE), "keep_alive": -1})
    say(f"судья {JUDGE} в памяти, не выгружается")


def start():
    present = wait_ollama()
    running = strata.up()
    if not running:
        free = free_mib()
        if free < NEEDED_MIB:
            raise SystemExit(f"свободно {free} МиБ видеопамяти, нужно {NEEDED_MIB}: закройте то, что занимает карту")
    others = [name for name in present if not name.startswith(JUDGE)]
    if others:
        say(f"внимание: в Ollama уже загружено {', '.join(others)} — память может не сойтись")
    load_judge()
    if running:
        say("STRATA уже отвечает — не перезапускаю (порядок и запас остаются как при её запуске)")
    else:
        say(f"STRATA: запуск пресета {strata.PRESET}, запас {RESERVE} МиБ, контекст {CONTEXT}, картинки {VISION}")
        subprocess.run([strata.CMD, "launch", "--preset", strata.PRESET, "--vision", VISION, "--set", f"vram-reserve-mib={RESERVE}", "--set", f"max-context={CONTEXT}",
                        "--yes", "--no-tui"], check=True, capture_output=True, timeout=900, creationflags=NO_WINDOW)
        for _ in range(180):
            if strata.up():
                break
            time.sleep(5)
        else:
            raise SystemExit("STRATA не поднялась за 15 минут")
    say("STRATA отвечает")
    os.environ.update(JUDGE_MODEL=JUDGE, LOCAL_MODEL=MODEL, LOCAL_BASE_URL=strata.BASE, LOCAL_API_KEY=strata.key())
    server.main()


def stop():
    subprocess.run([strata.CMD, "launch", "--stop", "--preset", strata.PRESET, "--no-tui"],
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
    stop() if sys.argv[1:] == ["stop"] else start()
