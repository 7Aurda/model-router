"""Сторож игр: одна связка на машину у любого пользователя Windows, на время игры — видеопамять игре.

Обычный режим: судья clef в Ollama (закреплён), STRATA с запасом 6500 МиБ и кэшем экспертов «авто» — 18,7 ГБ.
Игровой режим: судья выгружен, STRATA с кэшем экспертов GAME_CACHE (1024 → 6,0 ГБ, Гермес 120–125 ток/с —
замер 15.12, bench/strata_game.py). Судья и маршрутизатор во время игры не нужны, Гермес работает (решение 15.12).

Игра — процесс любого сеанса Windows (psutil; nvidia-smi без прав администратора видит только свой сеанс —
случай 16.12), чей файл лежит в папке игр (GUARD_GAME_DIRS) или называется как в GUARD_GAME_EXES. Игра пропала
на GUARD_CALM_S секунд — обычный режим.

Сторож работает в любой сессии: задача «model-router stack» стоит на вход любого пользователя
(scripts/install_autostart.ps1). Хозяин один — тот, кто держит блокировку GUARD_LOCK в общей папке STRATA;
остальные ждут её, пока хозяин не уйдёт (выход из Windows). Данные STRATA общие (bench/strata_ctl.py STATE_ROOT),
поэтому пресет, ключ и движок одинаковы у любого пользователя.

Журнал — logs/stack.txt (через start_stack): режим, имена файлов игр, время; ничего из диалогов.
"""
import json
import msvcrt
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import strata_ctl as strata

OLLAMA = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
JUDGE = os.environ.get("JUDGE_MODEL", "clef-q4-g16")
RESERVE = int(os.environ.get("STACK_RESERVE_MIB") or 6500)
CONTEXT = int(os.environ.get("STACK_CONTEXT") or 131072)  # замер 16.12: 17,4 ГБ, −4% скорости к 65 536
VISION = os.environ.get("STACK_VISION") or "cpu"
GAME_CACHE = int(os.environ.get("GUARD_GAME_CACHE") or 1024)
CALM_S = int(os.environ.get("GUARD_CALM_S") or 120)        # игра закрылась — ждём, не перезапустится ли (загрузчики)
TICK_S = int(os.environ.get("GUARD_TICK_S") or 10)
GAME_DIRS = [d for d in (os.environ.get("GUARD_GAME_DIRS") or
             r"E:\Steam\steamapps\common;E:\Games;C:\Program Files (x86)\Steam\steamapps\common;"
             r"C:\Program Files\Epic Games;C:\XboxGames").split(";") if d]
GAME_EXES = [n for n in (os.environ.get("GUARD_GAME_EXES") or
             "ManorLords-Win64-Shipping.exe;ManorLords.exe").split(";") if n]   # список из арбитра AI3
SHARED = Path(strata.STATE_ROOT or os.environ.get("LOCALAPPDATA", ".")) / "Strata"
LOCK = Path(os.environ.get("GUARD_LOCK") or SHARED / "guard.lock")
STATE = SHARED / "guard-state.json"                          # в каком режиме запущена STRATA сейчас
NO_WINDOW = strata.NO_WINDOW


def say(text):
    print(f"{time.strftime('%H:%M:%S')} сторож: {text}", flush=True)


def is_game(path, dirs=None, exes=None):
    """Файл процесса — игра: лежит в одной из папок игр или называется как игра из списка."""
    p = path.replace("/", "\\").lower()
    name = p.rsplit("\\", 1)[-1]
    if any(name == e.lower() for e in (exes if exes is not None else GAME_EXES)):
        return True
    return any(p.startswith(d.rstrip("\\").lower() + "\\") for d in (dirs if dirs is not None else GAME_DIRS))


def gpu_paths():
    """Полные пути процессов на видеокарте — у всех пользователей (nvidia-smi -q -d PIDS)."""
    out = subprocess.run(["nvidia-smi", "-q", "-d", "PIDS"], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=30, creationflags=NO_WINDOW).stdout
    return [line.split(":", 1)[1].strip() for line in out.splitlines() if line.strip().startswith("Name")]


def session_paths():
    """Пути процессов всех сеансов Windows. nvidia-smi без прав администратора видит только свой сеанс
    (16.12: игра Sedoy не попала в список сторожа User3), а psutil отдаёт путь и чужого процесса."""
    import psutil
    paths = []
    for p in psutil.process_iter(["exe"]):
        if p.info.get("exe"):                                  # закрытые системные процессы — None
            paths.append(p.info["exe"])
    return paths


def games():
    """Игра — процесс из папки игр или из списка имён в любом сеансе; nvidia-smi — на случай сбоя psutil."""
    paths = gpu_paths()
    try:
        paths += session_paths()
    except Exception as error:
        say(f"psutil не ответил ({type(error).__name__}) — игры ищу только в своём сеансе")
    return sorted({Path(p).name for p in paths if is_game(p)})


def target(mode, playing, last_game, now, calm_s=CALM_S):
    """Какой режим нужен: игра есть — игровой сразу; игры нет CALM_S секунд — обычный."""
    if playing:
        return "game"
    if mode == "game" and last_game is not None and now - last_game < calm_s:
        return "game"
    return "normal"


def ollama(path, body=None, timeout=300):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(OLLAMA + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def judge_loaded():
    try:
        return any(m["name"].startswith(JUDGE) for m in ollama("/api/ps", timeout=10).get("models", []))
    except OSError:
        return False


def judge_unload():
    if judge_loaded():
        ollama("/api/generate", {"model": JUDGE, "keep_alive": 0}, timeout=120)
        say("судья выгружен")


def judge_load():
    from router import policy
    for _ in range(60):                                    # при входе в Windows Ollama может подняться позже нас
        try:
            ollama("/v1/systemone", {**policy.build_request("прогрев", JUDGE), "keep_alive": -1})
            say(f"судья {JUDGE} в памяти")
            return
        except OSError:
            time.sleep(5)
    say("Ollama не ответила за 5 минут — STRATA запускается без судьи")


def strata_launch(mode):
    """Запуск STRATA в режиме. Кэш экспертов передаётся всегда: любой --set переписывает настройки пресета."""
    cache = GAME_CACHE if mode == "game" else 0           # 0 — «авто»
    result = strata.run(["launch", "--preset", strata.PRESET, "--vision", VISION, "--set", f"vram-reserve-mib={RESERVE}",
                "--set", f"max-context={CONTEXT}", "--set", f"expert-cache={cache}", "--yes", "--no-tui"],
               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    if result.returncode:                                  # причина — последняя строка STRATA (ключ она не печатает)
        last = (result.stderr or result.stdout or "").strip().splitlines()[-1:] or ["?"]
        raise RuntimeError(f"STRATA не запустилась (код {result.returncode}): {last[0][:300]}")
    for _ in range(180):
        if strata.up():
            return
        time.sleep(5)
    raise RuntimeError("STRATA не поднялась за 15 минут")


def saved_mode():
    try:
        return json.loads(STATE.read_text(encoding="utf-8")).get("mode")
    except (OSError, ValueError):
        return None


def apply(mode, reason):
    """Перевод связки в режим. Порядок обычного режима обязателен: судья первым, потом STRATA (замер 14.12)."""
    t = time.time()
    say(f"режим {mode} ({reason})")
    if strata.up():
        strata.stop()
    if mode == "game":
        judge_unload()
    else:
        judge_load()
    strata_launch(mode)
    STATE.write_text(json.dumps({"mode": mode, "since": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    say(f"режим {mode} готов за {time.time() - t:.0f} с")


def take_lock(wait_s=30):
    """Блокировка на машину: держит хозяин, пока жив его процесс (снимается и при выходе из Windows)."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    handle = open(LOCK, "a+b")
    told = False
    while True:
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return handle
        except OSError:
            if not told:
                say("связкой управляет сторож другой сессии — жду")
                told = True
            time.sleep(wait_s)


def lock_busy():
    try:
        with open(LOCK, "a+b") as handle:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return False
    except OSError:
        return True


def run():
    lock = take_lock()                                     # noqa: F841 — держим до конца процесса
    say(f"хозяин связки: {os.environ.get('USERNAME')}")
    mode, last_game, down, first = None, None, 0, True
    while True:
        try:
            playing = games()
            now = time.time()
            if playing:
                last_game = now
            want = target(mode, playing, last_game, now)
            if first:                                      # после входа: связка могла остаться от прежнего хозяина
                first = False
                if strata.up() and saved_mode() == want and (want == "game" or judge_loaded()):
                    say(f"связка уже в режиме {want} — не перезапускаю")
                    mode = want
            if want != mode:
                why = "игра: " + ", ".join(playing) if playing else ("старт" if mode is None else f"игры нет {CALM_S} с")
                mode = None                                # сбой посреди перевода — повторим на следующем круге
                apply(want, why)
                mode, down = want, 0
                if mode == "game":                         # перевод идёт ~50 с: спокойный период — от его конца
                    last_game = time.time()
            elif mode == "game" and judge_loaded():        # маршрутизатор закрепляет судью каждым запросом
                judge_unload()
            else:
                down = 0 if strata.up() else down + 1
                if down >= 3:                              # STRATA упала — поднимаем в том же режиме
                    apply(mode, "STRATA не отвечает 3 проверки подряд")
                    down = 0
        except Exception as error:                         # сторож не умирает от одного сбоя: пишет и ждёт
            say(f"сбой: {type(error).__name__}: {str(error)[:300]}")
            time.sleep(60)
        time.sleep(TICK_S)


def start_thread():
    thread = threading.Thread(target=run, name="game-guard", daemon=True)
    thread.start()
    return thread
