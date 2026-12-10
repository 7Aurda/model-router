"""Повторы для QAT и qwen4: каждая решённая в 1-м прогоне задача — ещё 2 раза (как у gemma4:26b в pipeline.reruns).
Пропускает наборы, уже повторённые (успешный лог в logs/inspect/reruns). В конце пересобирает HTML-отчёт.
Журнал: logs/inspect/reruns-more.txt. Запуск: .venv\\Scripts\\python.exe bench\\reruns_more.py
"""
import subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

P.JOURNAL = P.LOGS / "reruns-more.txt"
RERUNS = P.LOGS / "reruns"


def done_reruns(model):
    from inspect_ai.log import list_eval_logs, read_eval_log
    out = set()
    if not RERUNS.exists():
        return out
    for info in list_eval_logs(str(RERUNS), recursive=False):
        h = read_eval_log(info, header_only=True)
        if h.status == "success" and h.eval.model.split("/", 1)[-1] == model:
            out.add(h.eval.task.split("/")[-1])
    return out


def main():
    for model, env in (("gemma4:26b-a4b-it-qat", None), ("qwen4-moe", P.qwen4_env())):
        if env is None:
            P.restore_ollama()
        else:
            P.set_ollama(env)
        first = P.results(P.STAGE1, model); have = done_reruns(model)
        for task in P.CLAUDE_TASKS:
            ok = [i for i, v in first.get(task, {}).items() if v[0]]
            if task in have or not ok:
                continue
            P.say(f"  {model} · {task}: {len(ok)} задач × 2")
            P.inspect_eval(task, f"ollama/{model}", RERUNS, P.ids_arg(ok) + ["--epochs", "2", "--time-limit", "1800",
                                                                              "--fail-on-error", "0.5"])
    P.restore_ollama()
    subprocess.run([P.PY, str(P.ROOT / "bench" / "report_html.py")], cwd=P.ROOT)
    P.say("готово")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        P.say(f"СБОЙ: {e!r}")
        P.restore_ollama()
