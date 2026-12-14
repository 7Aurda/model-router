"""qwen4 35B-A3B на движке Strata: те же 8 наборов этапа 1 и те же повторы, что у Ollama-моделей.

Условия этапа 1: --limit 50 --sample-shuffle 42, лимит ответа 16384, time-limit 1800, max-connections 1 → logs/inspect/stage1.
Сервер Strata уже запущен (OpenAI-совместимый API на 127.0.0.1:8090/v1). Пока идёт прогон, каждые 10 с пишется
свободная ОЗУ (GlobalMemoryStatusEx); минимум по набору — в журнал logs/inspect/strata-contest.txt.
Повторы (--reruns): задачи, решённые в этапе 1, ещё 2 раза (--epochs 2) → logs/inspect/reruns; «решено» = 3 из 3,
как в pipeline.reruns для gemma4 (7 наборов без bfcl).
Запуск: .venv\\Scripts\\python.exe bench\\strata_contest.py qwen4-35b-a3b-ud-iq4_xs [--reruns]
"""
import ctypes
import json
import os
import sys
import threading
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

P.JOURNAL = P.LOGS / "strata-contest.txt"
BASE = os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8090/v1")


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_ram_gib():
    s = _MemStatus()
    s.dwLength = ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise OSError("GlobalMemoryStatusEx failed")
    return s.ullAvailPhys / 2**30


class RamWatch:
    def __init__(self):
        self.low, self._stop = None, threading.Event()

    def _run(self):
        while not self._stop.wait(10):
            v = free_ram_gib()
            self.low = v if self.low is None else min(self.low, v)

    def __enter__(self):
        self.low = free_ram_gib()
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def __exit__(self, *a):
        self._stop.set()


def done(model, task, log_dir=P.STAGE1):
    from inspect_ai.log import list_eval_logs, read_eval_log
    if not log_dir.exists():
        return False
    for info in list_eval_logs(str(log_dir), recursive=False):
        h = read_eval_log(info, header_only=True)
        if h.status == "success" and h.eval.model == f"openai-api/strata/{model}" and h.eval.task.split("/")[-1] == task:
            return True
    return False


def main(model):
    served = [m["id"] for m in json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/models", headers=__import__("strata_ctl").headers()), timeout=10))["data"]]
    if model not in served:
        raise SystemExit(f"Strata отдаёт {served}, а не {model}")
    os.environ["STRATA_BASE_URL"] = BASE
    os.environ.setdefault("STRATA_API_KEY", __import__("strata_ctl").key())
    for task in P.TASKS:
        if done(model, task):
            continue
        with RamWatch() as w:
            P.inspect_eval(task, f"openai-api/strata/{model}", P.STAGE1,
                           ["--limit", "50", "--sample-shuffle", "42", "--time-limit", "1800", "--fail-on-error", "0.2"])
        P.say(f"  свободная ОЗУ во время {task}: минимум {w.low:.1f} ГиБ")
    P.say(f"готово: {model}")


def reruns(model):
    res = P.results(P.STAGE1, f"strata/{model}")
    for task in P.CLAUDE_TASKS:
        ok = [i for i, v in res.get(task, {}).items() if v[0]]
        if not ok or done(model, task, P.LOGS / "reruns"):
            continue
        P.say(f"  strata/{model} · повтор {task}: {len(ok)} решённых x 2")
        with RamWatch() as w:
            P.inspect_eval(task, f"openai-api/strata/{model}", P.LOGS / "reruns",
                           P.ids_arg(ok) + ["--epochs", "2", "--time-limit", "1800", "--fail-on-error", "0.5"])
        P.say(f"  свободная ОЗУ во время повтора {task}: минимум {w.low:.1f} ГиБ")
    P.say(f"повторы готовы: {model}")


if __name__ == "__main__":
    main(sys.argv[1])
    if "--reruns" in sys.argv:
        reruns(sys.argv[1])
