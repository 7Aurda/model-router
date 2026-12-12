"""Скорость моделей Ollama той же пробой, что у Strata (speed_probe.py), в тех же раскладках, что в прогонах качества.

gemma4 и QAT — целиком на GPU (обычные настройки); qwen4-moe — раскладка qwen4_env (часть экспертов в ОЗУ),
после неё настройки Ollama возвращаются. Модель выгружается после замера.
Запуск: .venv\\Scripts\\python.exe bench\\ollama_speed_probe.py
"""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402
import speed_probe as S  # noqa: E402

P.JOURNAL = P.LOGS / "speed-probe.txt"
LABELS = {"gemma4:26b": "Ollama · gemma4:26b", "gemma4:26b-a4b-it-qat": "Ollama · gemma4 QAT", "qwen4-moe": "Ollama · qwen4 35B-A3B"}


def unload(model):
    body = json.dumps({"model": model, "keep_alive": 0}).encode()
    urllib.request.urlopen(urllib.request.Request(P.OLLAMA + "/api/generate", body, {"Content-Type": "application/json"}), timeout=120).read()


def main():
    for model, label in LABELS.items():
        if model == "qwen4-moe":
            P.set_ollama(P.qwen4_env())
        try:
            S.main(P.OLLAMA + "/v1", model, label)
            P.say(f"  {label}: {json.loads(S.OUT.read_text(encoding='utf-8'))[label]['decode_tps_median']} ток/с")
        finally:
            unload(model)
            if model == "qwen4-moe":
                P.restore_ollama()


if __name__ == "__main__":
    main()
