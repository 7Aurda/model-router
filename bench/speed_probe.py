"""Одна и та же проба скорости для любого OpenAI-совместимого сервера (Ollama /v1 и Strata /v1).

Запрос: тот же промпт, ответ до 512 токенов, потоком; 1 прогрев + 3 замера, медиана.
Скорость генерации = (completion_tokens − 1) / (время последнего фрагмента − время первого), часы клиента —
одинаково для обоих движков (размышления тоже токены и в счёт входят). Число токенов — usage сервера.
Пишет в logs/inspect/speed-probe.json: {метка: {...}}.
Запуск: .venv\\Scripts\\python.exe bench\\speed_probe.py <base_url> <model> <метка>
"""
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "logs" / "inspect" / "speed-probe.json"
PROMPT = "Напиши на Python функцию проверки палиндрома и три теста к ней. Объясни каждое решение подробно."
MAX_TOKENS = 512


def _key(base):
    """Ключ STRATA (порт 8090) — из strata_ctl; остальным серверам — прежнее «local»."""
    if ":8090" in base:
        import strata_ctl
        return strata_ctl.key()
    return os.environ.get("STRATA_API_KEY", "local")


def one(base, model):
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": MAX_TOKENS,
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + _key(base)})
    t0 = time.perf_counter(); first = last = None; usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            j = json.loads(line[5:])
            if j.get("usage"):
                usage = j["usage"]
            for c in j.get("choices") or []:
                d = c.get("delta") or {}
                if any(d.get(k) for k in ("content", "reasoning_content", "reasoning")):
                    now = time.perf_counter(); first = first or now; last = now
    if not usage or not usage.get("completion_tokens"):
        raise RuntimeError(f"{model}: сервер не вернул usage.completion_tokens")
    if first is None or last <= first:
        raise RuntimeError(f"{model}: нет потока токенов")
    n = usage["completion_tokens"]
    return {"tokens": n, "ttft_s": round(first - t0, 3), "decode_tps": round((n - 1) / (last - first), 1)}


def main(base, model, label):
    one(base, model)  # прогрев / загрузка
    runs = [one(base, model) for _ in range(3)]
    res = {"base": base, "model": model, "runs": runs, "max_tokens": MAX_TOKENS,
           "decode_tps_median": statistics.median(r["decode_tps"] for r in runs),
           "at": time.strftime("%Y-%m-%d %H:%M")}
    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    data[label] = res
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(label, res["decode_tps_median"], [r["decode_tps"] for r in runs], [r["tokens"] for r in runs])


if __name__ == "__main__":
    main(*sys.argv[1:4])
