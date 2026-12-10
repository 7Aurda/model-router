"""gpqa_diamond заново с лимитом ответа 30 000 токенов (было 16 384) для gemma4:26b и QAT.

Зачем: в 1-м прогоне лимит обрезал рассуждения (QAT 24/50, gemma4 9/50) — сравнение было нечестным.
Те же 50 задач, что в 1-м прогоне (--limit 50 --sample-shuffle 42). Контекст модели 32 768 (замер /api/ps
10.12.2026), вопрос gpqa короче 1 000 токенов — 30 000 на ответ помещаются. Настройки Ollama исходные.
Логи: logs/inspect/gpqa30k, журнал: logs/inspect/gpqa30k.txt. Запуск: .venv\\Scripts\\python.exe bench\\gpqa_long.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

P.JOURNAL = P.LOGS / "gpqa30k.txt"
OUT = P.LOGS / "gpqa30k"
MODELS = ["gemma4:26b", "gemma4:26b-a4b-it-qat"]


def main():
    from inspect_ai.log import list_eval_logs, read_eval_log
    done = set()
    if OUT.exists():
        for info in list_eval_logs(str(OUT), recursive=False):
            h = read_eval_log(info, header_only=True)
            if h.status == "success":
                done.add(h.eval.model.split("/", 1)[-1])
    P.restore_ollama()
    for model in MODELS:
        if model in done:
            P.say(f"  {model}: уже есть, пропуск"); continue
        P.say(f"  {model} · gpqa_diamond, лимит ответа 30000")
        P.inspect_eval("gpqa_diamond", f"ollama/{model}", OUT,
                       ["--limit", "50", "--sample-shuffle", "42", "--time-limit", "1800", "--fail-on-error", "0.2"],
                       max_tokens=30000)
    P.say("готово")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        P.say(f"СБОЙ: {e!r}")
        P.restore_ollama()
