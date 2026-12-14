"""qwen4 35B-A3B на движке Strata: gpqa_diamond с лимитом ответа 30 000, те же 50 задач, что у Ollama-моделей.

Сервер Strata уже запущен (strata launch, OpenAI-совместимый API на 127.0.0.1:8090/v1); Ollama не нужна.
Логи → logs/inspect/gpqa30k, журнал → logs/inspect/strata-gpqa.txt.
Запуск: .venv\\Scripts\\python.exe bench\\strata_gpqa.py qwen4-35b-a3b-balanced
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

P.JOURNAL = P.LOGS / "strata-gpqa.txt"
BASE = os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8090/v1")
OUT = P.LOGS / "gpqa30k"


def main(model):
    served = [m["id"] for m in json.load(urllib.request.urlopen(BASE + "/models", timeout=10))["data"]]
    if model not in served:
        raise SystemExit(f"Strata отдаёт {served}, а не {model}")
    os.environ["STRATA_BASE_URL"] = BASE
    os.environ.setdefault("STRATA_API_KEY", __import__("strata_ctl").key())
    P.say(f"  strata/{model} · gpqa_diamond, лимит ответа 30000")
    P.inspect_eval("gpqa_diamond", f"openai-api/strata/{model}", OUT,
                   ["--limit", "50", "--sample-shuffle", "42", "--time-limit", "1800", "--fail-on-error", "0.2"],
                   max_tokens=30000)
    P.say("готово")


if __name__ == "__main__":
    main(sys.argv[1])
