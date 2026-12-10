"""Дозамер qwen4 35B-A3B до уровня gemma4: gpqa_diamond с лимитом ответа 30 000 и повтор bigcodebench.

1. gpqa_diamond, те же 50 задач (--limit 50 --sample-shuffle 42), лимит ответа 30 000 → logs/inspect/gpqa30k.
2. bigcodebench: задачи, решённые qwen4 в 1-м прогоне, ещё 2 раза (--epochs 2) → logs/inspect/reruns,
   как у gemma4 в стадии reruns (решено = 3 из 3).
Раскладка Ollama — та же, что в 1-м прогоне qwen4 (qwen4_env: часть экспертов в ОЗУ); после — исходные настройки.
Журнал: logs/inspect/qwen4-complete.txt. Запуск: .venv\\Scripts\\python.exe bench\\qwen4_complete.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

P.JOURNAL = P.LOGS / "qwen4-complete.txt"
MODEL = "qwen4-moe"
GPQA_OUT = P.LOGS / "gpqa30k"
RERUNS = P.LOGS / "reruns"


def has_success(log_dir, task):
    from inspect_ai.log import list_eval_logs, read_eval_log
    if not log_dir.exists():
        return False
    for info in list_eval_logs(str(log_dir), recursive=False):
        h = read_eval_log(info, header_only=True)
        if h.status == "success" and h.eval.model.split("/", 1)[-1] == MODEL and h.eval.task.split("/")[-1] == task:
            return True
    return False


def context_length():
    import json, urllib.request
    try:
        ps = json.load(urllib.request.urlopen(P.OLLAMA + "/api/ps", timeout=10))
    except Exception:
        return None
    return {m["name"]: m.get("context_length") for m in ps.get("models", [])}


def main():
    P.set_ollama(P.qwen4_env())
    if has_success(GPQA_OUT, "gpqa_diamond"):
        P.say("  gpqa 30k: уже есть, пропуск")
    else:
        P.say(f"  {MODEL} · gpqa_diamond, лимит ответа 30000")
        P.inspect_eval("gpqa_diamond", f"ollama/{MODEL}", GPQA_OUT,
                       ["--limit", "50", "--sample-shuffle", "42", "--time-limit", "1800", "--fail-on-error", "0.2"],
                       max_tokens=30000)
        P.say(f"  контекст загруженной модели: {context_length()}")
    if has_success(RERUNS, "bigcodebench"):
        P.say("  повтор bigcodebench: уже есть, пропуск")
    else:
        ok = [i for i, v in P.results(P.STAGE1, MODEL).get("bigcodebench", {}).items() if v[0]]
        P.say(f"  {MODEL} · повтор bigcodebench: {len(ok)} решённых задач × 2")
        P.inspect_eval("bigcodebench", f"ollama/{MODEL}", RERUNS,
                       P.ids_arg(ok) + ["--epochs", "2", "--time-limit", "1800", "--fail-on-error", "0.5"])
    P.restore_ollama()
    P.say("готово")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        P.say(f"СБОЙ: {e!r}")
        P.restore_ollama()
